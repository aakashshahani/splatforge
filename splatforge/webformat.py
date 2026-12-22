"""Compact streaming format for the web viewer (.sfg).

A trained scene is ~248 bytes per splat as a PLY. This packs it into 20:

  * splats are sorted along a Morton curve and cut into chunks of 256, so each chunk
    covers a small region of space; positions, log-scales and colors are quantized
    against that chunk's own min/max (u16 for position, u8 for the rest)
  * rotations use the smallest-three encoding: 2 bits for the dropped component,
    10 bits for each of the other three
  * the 45 higher-order SH coefficients are vector-quantized with k-means into a shared
    codebook; each splat stores a u16 index
  * chunks are written in shuffled order, so a viewer that renders while streaming
    sees the whole scene fill in at once rather than sweeping across it

Layout (little-endian):

    header   'SFG1', u32 version, u32 splats, u32 chunks, u32 sh_degree, u32 codebook_size
    codebook codebook_size x rest_dim float16 (rest_dim = 3 * ((deg+1)^2 - 1)), padded to 4B
    chunks   num_chunks x [18 x f32 ranges | 256 x 5 x u32 packed splats]

Packed splat words:
    0  rotation (idx << 30 | a << 20 | b << 10 | c)
    1  pos.x | pos.y << 16
    2  pos.z | sh_index << 16
    3  scale.x | scale.y << 8 | scale.z << 16 | opacity << 24
    4  r | g << 8 | b << 16
"""

from __future__ import annotations

import struct

import numpy as np
import torch

from .sh import C0

CHUNK = 256
MAGIC = b"SFG1"
VERSION = 1


def morton_order(xyz: np.ndarray) -> np.ndarray:
    """Indices sorting points along a 3D Z-order curve (10 bits per axis)."""
    lo, hi = np.percentile(xyz, 1, axis=0), np.percentile(xyz, 99, axis=0)
    q = np.clip((xyz - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    q = (q * 1023).astype(np.uint64)

    def spread(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    code = spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2)
    return np.argsort(code, kind="stable")


def pack_rotations(q: np.ndarray) -> np.ndarray:
    """Smallest-three encoding of (w, x, y, z) quaternions into u32."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    largest = np.abs(q).argmax(1)
    sign = np.sign(q[np.arange(len(q)), largest])
    q = q * np.where(sign == 0, 1, sign)[:, None]
    rest = _drop_columns(q, largest)
    s = np.sqrt(2.0)
    v = np.clip(np.round((rest * s * 0.5 + 0.5) * 1023), 0, 1023).astype(np.uint32)
    return (largest.astype(np.uint32) << 30) | (v[:, 0] << 20) | (v[:, 1] << 10) | v[:, 2]


def _drop_columns(q: np.ndarray, drop: np.ndarray) -> np.ndarray:
    keep = np.ones_like(q, dtype=bool)
    keep[np.arange(len(q)), drop] = False
    return q[keep].reshape(len(q), 3)


def unpack_rotations(packed: np.ndarray) -> np.ndarray:
    idx = (packed >> 30).astype(int)
    v = np.stack([(packed >> 20) & 1023, (packed >> 10) & 1023, packed & 1023], 1)
    rest = (v / 1023.0 - 0.5) * 2 / np.sqrt(2.0)
    largest = np.sqrt(np.clip(1 - (rest**2).sum(1), 0, 1))
    out = np.zeros((len(packed), 4))
    for i in range(4):
        rows = idx == i
        cols = [c for c in range(4) if c != i]
        out[np.ix_(rows, cols)] = rest[rows]
        out[rows, i] = largest[rows]
    return out


def kmeans(x: torch.Tensor, k: int, iters: int = 12, batch: int = 16384, seed: int = 0):
    """Plain Lloyd's k-means on the GPU, batched so the distance matrix stays small."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    k = min(k, len(x))
    centers = x[torch.randperm(len(x), generator=g, device=x.device)[:k]].clone()
    assign = torch.empty(len(x), dtype=torch.long, device=x.device)
    for _ in range(iters):
        for i in range(0, len(x), batch):
            assign[i : i + batch] = torch.cdist(x[i : i + batch], centers).argmin(1)
        sums = torch.zeros_like(centers).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).clamp_min(1).unsqueeze(1)
        empty = torch.bincount(assign, minlength=k) == 0
        centers = torch.where(empty[:, None], centers, sums / counts)
    for i in range(0, len(x), batch):
        assign[i : i + batch] = torch.cdist(x[i : i + batch], centers).argmin(1)
    return centers, assign


def _quantize(v: np.ndarray, lo: np.ndarray, hi: np.ndarray, levels: int) -> np.ndarray:
    t = (v - lo) / np.maximum(hi - lo, 1e-12)
    return np.clip(np.round(t * levels), 0, levels).astype(np.uint32)


def export(gaussians, path, codebook_size: int = 4096, min_opacity: float = 1 / 255,
           seed: int = 0) -> dict:
    """Write a trained Gaussians model to the .sfg format. Returns a small summary."""
    if not 1 <= codebook_size <= 65536:
        raise ValueError(f"codebook_size must be 1..65536 (splats store a u16 index), "
                         f"got {codebook_size}")
    with torch.no_grad():
        opac = gaussians.opacities.detach().cpu().numpy()
        keep = opac >= min_opacity
        means = gaussians.means.detach().cpu().numpy()[keep].astype(np.float64)
        log_s = gaussians.log_scales.detach().cpu().numpy()[keep].astype(np.float64)
        quats = gaussians.quats.detach().cpu().numpy()[keep].astype(np.float64)
        opac = opac[keep]
        rgb = (gaussians.sh_dc.detach()[:, 0].cpu().numpy()[keep] * C0 + 0.5).astype(np.float64)
        degree = gaussians.max_sh_degree
        rest = gaussians.sh_rest.detach()[torch.from_numpy(keep).to(gaussians.sh_rest.device)]

    n = len(means)
    if n == 0:
        raise ValueError(f"no splats left after dropping those under opacity {min_opacity}")
    kept = np.nonzero(keep)[0]
    order = morton_order(means)
    means, log_s, quats, opac, rgb = means[order], log_s[order], quats[order], opac[order], rgb[
        order
    ]

    rest_dim = 3 * ((degree + 1) ** 2 - 1)
    if degree > 0 and rest_dim > 0:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        feats = rest.reshape(len(rest), -1)[torch.from_numpy(order)].to(dev).float()
        codebook, assign = kmeans(feats, codebook_size, seed=seed)
        codebook = codebook.cpu().numpy().astype(np.float16)
        sh_index = assign.cpu().numpy().astype(np.uint32)
        sh_err = float((feats - torch.from_numpy(codebook.astype(np.float32)).to(dev)[assign])
                       .abs().mean())
    else:
        codebook = np.zeros((0, rest_dim), dtype=np.float16)
        sh_index = np.zeros(n, dtype=np.uint32)
        sh_err = 0.0

    num_chunks = (n + CHUNK - 1) // CHUNK
    pad = num_chunks * CHUNK - n

    def padded(a, fill):
        if pad == 0:
            return a
        return np.concatenate([a, np.repeat(np.asarray(fill, dtype=a.dtype)[None], pad, 0)])

    means = padded(means, means[-1])
    log_s = padded(log_s, log_s[-1])
    quats = padded(quats, [1.0, 0, 0, 0])
    opac = padded(opac, 0.0)  # padding splats are invisible
    rgb = padded(rgb, rgb[-1])
    sh_index = padded(sh_index, 0)

    def ranges(a):
        a = a.reshape(num_chunks, CHUNK, -1)
        return a.min(1), a.max(1)

    p_lo, p_hi = ranges(means)
    s_lo, s_hi = ranges(log_s)
    c_lo, c_hi = ranges(rgb)
    rep = np.repeat  # broadcast chunk ranges to their splats

    def per_splat(r):
        return rep(r, CHUNK, axis=0)

    pos_q = _quantize(means, per_splat(p_lo), per_splat(p_hi), 65535)
    sc_q = _quantize(log_s, per_splat(s_lo), per_splat(s_hi), 255)
    col_q = _quantize(rgb, per_splat(c_lo), per_splat(c_hi), 255)
    op_q = np.clip(np.round(opac * 255), 0, 255).astype(np.uint32)

    words = np.empty((num_chunks * CHUNK, 5), dtype=np.uint32)
    words[:, 0] = pack_rotations(quats)
    words[:, 1] = pos_q[:, 0] | (pos_q[:, 1] << 16)
    words[:, 2] = pos_q[:, 2] | (sh_index << 16)
    words[:, 3] = sc_q[:, 0] | (sc_q[:, 1] << 8) | (sc_q[:, 2] << 16) | (op_q << 24)
    words[:, 4] = col_q[:, 0] | (col_q[:, 1] << 8) | (col_q[:, 2] << 16)
    words = words.reshape(num_chunks, CHUNK * 5)

    headers = np.concatenate([p_lo, p_hi, s_lo, s_hi, c_lo, c_hi], 1).astype(np.float32)
    chunk_order = np.random.default_rng(seed).permutation(num_chunks)
    # which original splat ends up in each slot of the file (-1 for padding)
    slots = np.concatenate([kept[order], np.full(pad, -1)])
    file_order = slots.reshape(num_chunks, CHUNK)[chunk_order].ravel()

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<5I", VERSION, n, num_chunks, degree, len(codebook)))
        cb = codebook.astype("<f2").tobytes()
        f.write(cb + b"\0" * (-len(cb) % 4))
        for c in chunk_order:
            f.write(headers[c].astype("<f4").tobytes())
            f.write(words[c].astype("<u4").tobytes())

    size = 24 + len(cb) + (-len(cb) % 4) + num_chunks * (72 + CHUNK * 20)
    return {"splats": n, "chunks": num_chunks, "bytes": size, "sh_degree": degree,
            "codebook": len(codebook), "sh_mean_abs_error": sh_err, "file_order": file_order}


def load(path) -> dict:
    """Decode an .sfg file back into float arrays (used by tests and for checking quality)."""
    data = open(path, "rb").read()
    if data[:4] != MAGIC:
        raise ValueError("not an .sfg file")
    version, n, num_chunks, degree, k = struct.unpack_from("<5I", data, 4)
    if version != VERSION:
        raise ValueError(f"this .sfg file is format version {version}; only {VERSION} can be read")
    rest_dim = 3 * ((degree + 1) ** 2 - 1)
    off = 24
    codebook = np.frombuffer(data, "<f2", k * rest_dim, off).reshape(k, rest_dim)
    off += k * rest_dim * 2
    off += -off % 4
    stride = 72 + CHUNK * 20
    out = {key: [] for key in ("means", "log_scales", "quats", "opacities", "rgb", "sh_rest")}
    for c in range(num_chunks):
        base = off + c * stride
        h = np.frombuffer(data, "<f4", 18, base).astype(np.float64)
        w = np.frombuffer(data, "<u4", CHUNK * 5, base + 72).reshape(CHUNK, 5)
        p_lo, p_hi, s_lo, s_hi, c_lo, c_hi = h[0:3], h[3:6], h[6:9], h[9:12], h[12:15], h[15:18]
        pos = np.stack([w[:, 1] & 0xFFFF, w[:, 1] >> 16, w[:, 2] & 0xFFFF], 1) / 65535.0
        sc = np.stack([w[:, 3] & 255, (w[:, 3] >> 8) & 255, (w[:, 3] >> 16) & 255], 1) / 255.0
        col = np.stack([w[:, 4] & 255, (w[:, 4] >> 8) & 255, (w[:, 4] >> 16) & 255], 1) / 255.0
        out["means"].append(p_lo + pos * (p_hi - p_lo))
        out["log_scales"].append(s_lo + sc * (s_hi - s_lo))
        out["rgb"].append(c_lo + col * (c_hi - c_lo))
        out["opacities"].append((w[:, 3] >> 24) / 255.0)
        out["quats"].append(unpack_rotations(w[:, 0]))
        idx = w[:, 2] >> 16
        out["sh_rest"].append(codebook[idx].astype(np.float64) if k else np.zeros((CHUNK, 0)))
    res = {key: np.concatenate(v) for key, v in out.items()}
    res["count"], res["sh_degree"] = n, degree
    return res
