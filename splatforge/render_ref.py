"""Reference Gaussian splatting renderer in plain PyTorch.

Slow, but simple enough to trust. Gradients come from autograd. It defines the exact
semantics the CUDA rasterizer has to reproduce:

  * a Gaussian affects every pixel of every tile its 3-sigma bounding box touches;
  * per pixel, Gaussians are blended front to back in order of view-space depth;
  * alpha = min(0.99, opacity * exp(-0.5 d^T Sigma'^-1 d)), and contributions with
    alpha < 1/255 are skipped;
  * blending stops before the Gaussian that would drop transmittance below 1e-4;
  * pixel (i, j) is sampled at its center (i + 0.5, j + 0.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .gaussians import Gaussians, covariance_3d
from .scene import Camera
from .sh import eval_sh

NEAR = 0.2
LOWPASS = 0.3  # added to the 2D covariance so every splat covers at least ~1 pixel
ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
T_MIN = 1e-4
TILE = 16


@dataclass
class Projected:
    means2d: torch.Tensor  # (N, 2) pixel coordinates
    conics: torch.Tensor  # (N, 3) inverse 2D covariance (a, b, c) for [[a, b], [b, c]]
    depths: torch.Tensor  # (N,) view-space z
    radii: torch.Tensor  # (N,) int, 0 for culled Gaussians


def project(
    means: torch.Tensor, cov3d: torch.Tensor, cam: Camera
) -> Projected:
    """EWA splatting: project 3D Gaussians to 2D screen-space Gaussians."""
    p = means @ cam.R.T + cam.t
    z = p[:, 2]
    in_front = z > NEAR
    z = torch.where(in_front, z, torch.ones_like(z))  # keep culled entries finite

    x, y = p[:, 0], p[:, 1]
    u = cam.fx * x / z + cam.cx
    v = cam.fy * y / z + cam.cy

    # Jacobian of the perspective projection, evaluated at a point clamped to slightly
    # outside the view frustum so splats far off-screen don't blow up
    lim_x = 1.3 * 0.5 * cam.width / cam.fx
    lim_y = 1.3 * 0.5 * cam.height / cam.fy
    tx = (x / z).clamp(-lim_x, lim_x) * z
    ty = (y / z).clamp(-lim_y, lim_y) * z
    zeros = torch.zeros_like(z)
    J = torch.stack(
        [
            cam.fx / z, zeros, -cam.fx * tx / (z * z),
            zeros, cam.fy / z, -cam.fy * ty / (z * z),
        ],
        dim=-1,
    ).reshape(-1, 2, 3)
    T = J @ cam.R
    cov2d = T @ cov3d @ T.transpose(1, 2)

    a = cov2d[:, 0, 0] + LOWPASS
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1] + LOWPASS
    det = a * c - b * b
    ok = in_front & (det > 0)
    det = torch.where(ok, det, torch.ones_like(det))
    conics = torch.stack([c / det, -b / det, a / det], dim=-1)

    with torch.no_grad():
        mid = 0.5 * (a + c)
        lam = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
        radii = torch.ceil(3.0 * torch.sqrt(lam))
        on_screen = (
            (u + radii > 0) & (u - radii < cam.width) & (v + radii > 0) & (v - radii < cam.height)
        )
        radii = torch.where(ok & on_screen, radii, torch.zeros_like(radii)).int()

    return Projected(torch.stack([u, v], -1), conics, p[:, 2], radii)


def tile_rects(means2d: torch.Tensor, radii: torch.Tensor, width: int, height: int, tile: int):
    """Half-open tile index ranges [x0, x1) x [y0, y1) touched by each splat's bounding box."""
    tiles_x = (width + tile - 1) // tile
    tiles_y = (height + tile - 1) // tile
    r = radii.float()
    u, v = means2d.detach().unbind(-1)
    x0 = torch.floor((u - r) / tile).clamp(0, tiles_x).int()
    x1 = torch.ceil((u + r) / tile).clamp(0, tiles_x).int()
    y0 = torch.floor((v - r) / tile).clamp(0, tiles_y).int()
    y1 = torch.ceil((v + r) / tile).clamp(0, tiles_y).int()
    empty = radii == 0
    x1 = torch.where(empty, x0, x1)
    return x0, x1, y0, y1


def _composite(alpha: torch.Tensor, colors: torch.Tensor, depths: torch.Tensor, bg: torch.Tensor):
    """Front-to-back blending. alpha (P, K) with columns in depth order; colors (K, 3)."""
    log_1m = torch.log1p(-alpha)
    log_t_incl = torch.cumsum(log_1m, dim=1)
    include = log_t_incl >= math.log(T_MIN)  # cumulative, so this is always a prefix
    t_excl = torch.exp(log_t_incl - log_1m)
    w = alpha * t_excl * include
    t_final = torch.exp((log_1m * include).sum(1))
    rgb = w @ colors + t_final[:, None] * bg
    depth = w @ depths
    return rgb, 1.0 - t_final, depth


def _alpha(pix: torch.Tensor, means2d, conics, opacities):
    d = pix[:, None, :] - means2d[None, :, :]  # (P, K, 2)
    dx, dy = d[..., 0], d[..., 1]
    a, b, c = conics.unbind(-1)
    power = -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy
    alpha = torch.clamp(opacities * torch.exp(power), max=ALPHA_MAX)
    keep = (alpha >= ALPHA_MIN) & (power <= 0)
    return torch.where(keep, alpha, torch.zeros_like(alpha))


def rasterize(
    means2d: torch.Tensor,
    conics: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    depths: torch.Tensor,
    radii: torch.Tensor,
    width: int,
    height: int,
    bg: torch.Tensor,
    tile: int = TILE,
):
    """Tile-by-tile rasterization. Returns rgb (H, W, 3), alpha (H, W), depth (H, W)."""
    device = means2d.device
    x0, x1, y0, y1 = tile_rects(means2d, radii, width, height, tile)
    order = torch.argsort(depths.detach())

    dtype = means2d.dtype
    rgb = torch.zeros(height, width, 3, device=device, dtype=dtype)
    acc = torch.zeros(height, width, device=device, dtype=dtype)
    dep = torch.zeros(height, width, device=device, dtype=dtype)

    for ty in range((height + tile - 1) // tile):
        for tx in range((width + tile - 1) // tile):
            hits = (x0 <= tx) & (tx < x1) & (y0 <= ty) & (ty < y1)
            idx = order[hits[order]]
            px0, py0 = tx * tile, ty * tile
            px1, py1 = min(px0 + tile, width), min(py0 + tile, height)
            if idx.numel() == 0:
                rgb[py0:py1, px0:px1] = bg
                continue
            ys, xs = torch.meshgrid(
                torch.arange(py0, py1, device=device),
                torch.arange(px0, px1, device=device),
                indexing="ij",
            )
            pix = torch.stack([xs, ys], -1).reshape(-1, 2).to(dtype) + 0.5
            alpha = _alpha(pix, means2d[idx], conics[idx], opacities[idx])
            c, a, d = _composite(alpha, colors[idx], depths[idx], bg)
            h, w = py1 - py0, px1 - px0
            rgb[py0:py1, px0:px1] = c.reshape(h, w, 3)
            acc[py0:py1, px0:px1] = a.reshape(h, w)
            dep[py0:py1, px0:px1] = d.reshape(h, w)
    return rgb, acc, dep


def rasterize_bruteforce(
    means2d, conics, colors, opacities, depths, radii, width, height, bg, tile: int = TILE
):
    """Every pixel against every splat at once, no tiling loop. Only for tiny tests."""
    device = means2d.device
    x0, x1, y0, y1 = tile_rects(means2d, radii, width, height, tile)
    order = torch.argsort(depths.detach())
    means2d, conics, colors = means2d[order], conics[order], colors[order]
    opacities, depths = opacities[order], depths[order]
    x0, x1, y0, y1 = x0[order], x1[order], y0[order], y1[order]

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    pix = torch.stack([xs, ys], -1).reshape(-1, 2).to(means2d.dtype) + 0.5
    ptx = (xs // tile).reshape(-1, 1)
    pty = (ys // tile).reshape(-1, 1)
    touches = (x0 <= ptx) & (ptx < x1) & (y0 <= pty) & (pty < y1)  # (P, N)

    alpha = _alpha(pix, means2d, conics, opacities) * touches
    c, a, d = _composite(alpha, colors, depths, bg)
    return c.reshape(height, width, 3), a.reshape(height, width), d.reshape(height, width)


def render(
    gaussians: Gaussians,
    cam: Camera,
    bg: torch.Tensor | None = None,
    sh_degree: int | None = None,
    rasterizer=rasterize,
) -> dict:
    """Render a camera view. Returns rgb (H, W, 3), alpha, depth, plus per-splat info."""
    if sh_degree is None:
        sh_degree = gaussians.active_sh_degree
    return render_params(
        gaussians.means, gaussians.scales, gaussians.quats, gaussians.opacities, gaussians.sh,
        cam, bg, sh_degree, rasterizer,
    )


def render_params(
    means: torch.Tensor,
    scales: torch.Tensor,
    quats: torch.Tensor,
    opacities: torch.Tensor,
    sh: torch.Tensor,
    cam: Camera,
    bg: torch.Tensor | None = None,
    sh_degree: int = 3,
    rasterizer=rasterize,
) -> dict:
    """Functional core of render(): takes activated parameters directly."""
    if bg is None:
        bg = torch.zeros(3, device=means.device, dtype=means.dtype)

    cov3d = covariance_3d(scales, quats)
    proj = project(means, cov3d, cam)

    dirs = means - cam.center
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    colors = torch.clamp_min(eval_sh(sh, dirs, sh_degree) + 0.5, 0.0)

    rgb, alpha, depth = rasterizer(
        proj.means2d, proj.conics, colors, opacities, proj.depths, proj.radii,
        cam.width, cam.height, bg,
    )
    return {
        "rgb": rgb,
        "alpha": alpha,
        "depth": depth,
        "means2d": proj.means2d,
        "radii": proj.radii,
    }
