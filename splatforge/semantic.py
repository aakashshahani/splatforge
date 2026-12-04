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


# ---- optional: object masks for crisper boundaries -------------------------------------


class Segmenter:
    """Automatic object masks from Segment Anything (via transformers' mask-generation)."""

    def __init__(self, device="cuda", model="facebook/sam-vit-base", points_per_batch=64,
                 points_per_side=16):
        from transformers import pipeline

        self.pipe = pipeline("mask-generation", model=model, device=device,
                             points_per_batch=points_per_batch)
        self.points_per_side = points_per_side

    @torch.no_grad()
    def masks(self, image: torch.Tensor, min_area: float = 0.002,
              max_side: int = 512, full_res: bool = True) -> torch.Tensor:
        """image: (H, W, 3) uint8 -> (M, H, W) bool masks, smallest first.

        SAM runs on a copy no larger than max_side (it works at 1024 internally anyway,
        and full-size mask post-processing dominates time and memory). With full_res the
        masks are scaled back up with nearest-neighbour sampling; otherwise they are
        returned at the reduced size (see upsample_masks).
        """
        from PIL import Image

        H, W = image.shape[:2]
        pil = Image.fromarray(image.cpu().numpy())
        if max(H, W) > max_side:
            k = max_side / max(H, W)
            pil = pil.resize((round(W * k), round(H * k)), Image.Resampling.BILINEAR)
        out = self.pipe(pil, points_per_crop=self.points_per_side)
        masks = [torch.as_tensor(np_mask) for np_mask in out["masks"]]
        if not masks:
            return torch.zeros(0, H, W, dtype=torch.bool)
        m = torch.stack(masks).bool()
        if full_res:
            m = upsample_masks(m, H, W)
        area = m.flatten(1).float().mean(1)
        m = m[area >= min_area]
        return m[torch.argsort(m.flatten(1).sum(1))]


def upsample_masks(m: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Nearest-neighbour resize of (M, h, w) bool masks to (M, H, W)."""
    if len(m) == 0:
        return torch.zeros(0, H, W, dtype=torch.bool, device=m.device)
    if m.shape[1:] == (H, W):
        return m
    return F.interpolate(m[:, None].float(), size=(H, W), mode="nearest")[:, 0].bool()


@torch.no_grad()
def mask_features(image: torch.Tensor, masks: torch.Tensor, clip, down: int = 8,
                  pad: float = 0.1, batch: int = 32):
    """Embed each mask's object (background greyed out) and paint it into a low-res map.

    Returns (features (h, w, 512), covered (h, w) bool). Where masks overlap, the
    smallest (most specific) one wins.
    """
    H, W = image.shape[:2]
    dev = clip.device
    h, w = math.ceil(H / down), math.ceil(W / down)
    feats = torch.zeros(h, w, 512, device=dev)
    covered = torch.zeros(h, w, dtype=torch.bool, device=dev)
    if len(masks) == 0:
        return feats, covered
    x = image.to(dev).permute(2, 0, 1).float() / 255
    grey = x.mean(dim=(1, 2), keepdim=True)
    crops = []
    for m in masks:
        m = m.to(dev)
        ys, xs = torch.nonzero(m, as_tuple=True)
        y0, y1, x0, x1 = ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1
        side = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        half = int(side * (1 + pad)) // 2 + 1
        ya, yb = max(0, cy - half), min(H, cy + half)
        xa, xb = max(0, cx - half), min(W, cx + half)
        obj = torch.where(m[None, ya:yb, xa:xb], x[:, ya:yb, xa:xb], grey)
        crops.append(F.interpolate(obj[None], size=(224, 224), mode="bilinear",
                                   align_corners=False, antialias=True))
    crops = torch.cat(crops)
    emb = torch.cat([clip.images(crops[i : i + batch]) for i in range(0, len(crops), batch)])
    # paint largest first so the smallest mask covering a cell ends up on top
    low = F.interpolate(masks.float()[:, None].to(dev), size=(h, w), mode="area")[:, 0] > 0.5
    for i in reversed(range(len(masks))):
        feats[low[i]] = emb[i]
        covered |= low[i]
    return feats, covered


def combine(pyramid: torch.Tensor, masked: torch.Tensor, covered: torch.Tensor,
            mask_weight: float = 2.0) -> torch.Tensor:
    """Object features where a mask exists, nudged by the crop pyramid for context."""
    mixed = F.normalize(pyramid + mask_weight * masked, dim=-1)
    return torch.where(covered[..., None], mixed, pyramid)
