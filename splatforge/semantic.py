"""Language-searchable scenes: give every splat a CLIP embedding.

1. Dense 2D features. Each training photo is cut into overlapping crops at a few scales
   and every crop is embedded with CLIP; a pixel's feature is the Gaussian-weighted
   average of the crops covering it (in the spirit of LERF's crop pyramid).
2. PCA. Features are projected to a small basis so lifting stays cheap.
3. Lifting, with no training. For a fixed view, the rasterizer's backward pass returns
   dL/dcolor_i = sum_p w_ip * g_p, where w_ip is splat i's blending weight at pixel p.
   Feeding feature maps in as g gives each splat the weighted sum of the features it
   covers; dividing by sum_p w_ip (g = 1) gives the weighted average.
4. A k-means codebook over splat features, so each splat stores a 2-byte index and the
   browser only scores a few thousand codes against a text query.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
MODEL_ID = "openai/clip-vit-base-patch16"

# relevancy is measured against these, as in LERF
CANONICAL_NEGATIVES = ["object", "things", "stuff", "texture"]


class Clip:
    def __init__(self, device="cuda", dtype=torch.float32):  # fp16 is slower on GTX 16-series
        from transformers import CLIPModel, CLIPTokenizer

        self.device, self.dtype = device, dtype
        self.model = CLIPModel.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID)
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def images(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, h, w) floats in [0, 1], any size -> (B, 512) unit vectors."""
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        x = ((x.clamp(0, 1) - self.mean) / self.std).to(self.dtype)
        e = self.model.get_image_features(pixel_values=x).float()
        return F.normalize(e, dim=-1)

    @torch.no_grad()
    def texts(self, texts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        e = self.model.get_text_features(**tok).float()
        return F.normalize(e, dim=-1)


@torch.no_grad()
def dense_features(image: torch.Tensor, clip, scales=(0.15, 0.3, 0.5), down: int = 8,
                   batch: int = 64) -> torch.Tensor:
    """image: (H, W, 3) uint8 -> (ceil(H/down), ceil(W/down), 512) unit CLIP features.

    Per scale, crops sit on a regular half-overlapping grid (the image is edge-padded so
    the grid covers it), are embedded in batches, and are splatted back onto a low-res
    map with a Gaussian bump using a single fold, so crop centers count the most.
    """
    H, W = image.shape[:2]
    dev = clip.device
    x = image.to(dev).permute(2, 0, 1).float()[None] / 255
    h, w = math.ceil(H / down), math.ceil(W / down)
    out = torch.zeros(512, h, w, device=dev)
    for scale in scales:
        size = max(2 * down, round(scale * H / (2 * down)) * 2 * down)  # even multiple of down
        stride = size // 2
        ph = size + stride * max(0, math.ceil((H - size) / stride))
        pw = size + stride * max(0, math.ceil((W - size) / stride))
        xp = F.pad(x, (0, pw - W, 0, ph - H), mode="replicate")
        crops = xp.unfold(2, size, stride).unfold(3, size, stride)  # 1,3,ny,nx,S,S
        ny, nx = crops.shape[2], crops.shape[3]
        crops = crops.permute(0, 2, 3, 1, 4, 5).reshape(ny * nx, 3, size, size)
        emb = torch.cat([clip.images(crops[i : i + batch]) for i in range(0, len(crops), batch)])

        cs, ts = size // down, stride // down
        g = torch.linspace(-1, 1, cs, device=dev)
        bump = torch.exp(-2 * (g[:, None] ** 2 + g[None, :] ** 2)).reshape(1, cs * cs, 1)
        cols = (emb.T[:, None, :] * bump).reshape(512 * cs * cs, ny * nx)
        size_lo = (ph // down, pw // down)
        acc = F.fold(cols[None], size_lo, kernel_size=cs, stride=ts)[0]
        wsum = F.fold(bump.expand(1, cs * cs, ny * nx), size_lo, kernel_size=cs, stride=ts)[0]
        out += F.normalize(acc[:, :h, :w] / wsum[:, :h, :w].clamp_min(1e-6), dim=0)
    return F.normalize(out, dim=0).permute(1, 2, 0)


def fit_pca(samples: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (mean (D,), basis (k, D)) from samples (N, D)."""
    mean = samples.mean(0)
    _, _, v = torch.linalg.svd(samples - mean, full_matrices=False)
    return mean, v[:k]


@torch.no_grad()
def lift(gaussians, cameras, feature_maps, ext, bg=None):
    """Average 2D feature maps onto splats through the rasterizer's backward pass.

    feature_maps: list of (h, w, k) tensors, one per camera (any resolution; they are
    upsampled to the camera's). Returns (features (N, k), weight (N,)).
    """
    from .cuda import _Preprocess

    dev = gaussians.means.device
    n = len(gaussians)
    if bg is None:
        bg = torch.zeros(3, device=dev)
    k = feature_maps[0].shape[-1]
    kp = math.ceil(k / 3) * 3
    feat = torch.zeros(n, kp, device=dev)
    weight = torch.zeros(n, device=dev)
    opac = gaussians.opacities.contiguous()
    for cam, fmap in zip(cameras, feature_maps):
        cam = cam.to(dev)
        m2d, con, dep, radii, col = _Preprocess.apply(
            gaussians.means, gaussians.scales, gaussians.quats, gaussians.sh, cam,
            gaussians.active_sh_degree)
        m2d, con, dep, col = m2d.contiguous(), con.contiguous(), dep.contiguous(), col.contiguous()
        rgb, _, _, final_T, n_contrib, point_list, ranges = ext.rasterize_forward(
            m2d, con, col, opac, dep, radii, cam.width, cam.height, bg)
        H, W = cam.height, cam.width
        zeros1 = torch.zeros(H, W, device=dev)
        up = F.interpolate(fmap.to(dev).permute(2, 0, 1)[None].float(), size=(H, W),
                           mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        if kp > k:
            up = torch.cat([up, torch.zeros(H, W, kp - k, device=dev)], -1)

        def splat_sum(g_rgb):
            return ext.rasterize_backward(m2d, con, col, opac, dep, bg, point_list, ranges,
                                          final_T, n_contrib, W, H, g_rgb.contiguous(),
                                          zeros1, zeros1)[2]

        weight += splat_sum(torch.ones(H, W, 3, device=dev))[:, 0]
        for c in range(0, kp, 3):
            feat[:, c : c + 3] += splat_sum(up[..., c : c + 3])
    feat = feat[:, :k] / weight.clamp_min(1e-8)[:, None]
    return feat, weight


def relevancy(features: torch.Tensor, query: torch.Tensor, negatives: torch.Tensor,
              temperature: float = 0.1) -> torch.Tensor:
    """LERF-style relevancy of unit features (N, D) to a unit query (D,), in [0, 1]."""
    q = features @ query / temperature
    neg = features @ negatives.T / temperature  # (N, M)
    pair = torch.exp(q)[:, None] / (torch.exp(q)[:, None] + torch.exp(neg))
    return pair.min(dim=1).values
