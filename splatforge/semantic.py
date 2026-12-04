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
    def __init__(self, device="cuda", dtype=torch.float16):
        from transformers import CLIPModel, CLIPTokenizer

        self.device, self.dtype = device, dtype
        self.model = CLIPModel.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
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


def crop_boxes(h: int, w: int, size: int, stride: int) -> list[tuple[int, int]]:
    """Top-left corners of size x size crops covering an h x w image, edges included."""
    def starts(n):
        if n <= size:
            return [0]
        s = list(range(0, n - size + 1, stride))
        if s[-1] != n - size:
            s.append(n - size)
        return s
    return [(y, x) for y in starts(h) for x in starts(w)]


@torch.no_grad()
def dense_features(image: torch.Tensor, clip: Clip, scales=(0.15, 0.3, 0.5),
                   down: int = 8, batch: int = 64) -> torch.Tensor:
    """image: (H, W, 3) uint8 -> (H/down, W/down, 512) unit CLIP features."""
    H, W = image.shape[:2]
    x = image.to(clip.device).permute(2, 0, 1).float()[None] / 255
    h, w = math.ceil(H / down), math.ceil(W / down)
    out = torch.zeros(h, w, 512, device=clip.device)
    for scale in scales:
        size = max(32, round(scale * H))
        boxes = crop_boxes(H, W, size, max(1, size // 2))
        acc = torch.zeros(h, w, 512, device=clip.device)
        wsum = torch.zeros(h, w, 1, device=clip.device)
        # Gaussian weight over a crop, in low-res cells, so crop centers count most
        cs = max(1, size // down)
        g = torch.linspace(-1, 1, cs, device=clip.device)
        bump = torch.exp(-2 * (g[:, None] ** 2 + g[None, :] ** 2))[..., None]
        for i in range(0, len(boxes), batch):
            chunk = boxes[i : i + batch]
            crops = torch.cat([x[:, :, y : y + size, xx : xx + size] for y, xx in chunk])
            emb = clip.images(crops)
            for (y, xx), e in zip(chunk, emb):
                y0, x0 = y // down, xx // down
                y1, x1 = min(h, y0 + cs), min(w, x0 + cs)
                b = bump[: y1 - y0, : x1 - x0]
                acc[y0:y1, x0:x1] += b * e
                wsum[y0:y1, x0:x1] += b
        out += F.normalize(acc / wsum.clamp_min(1e-6), dim=-1)
    return F.normalize(out, dim=-1)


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
