"""CUDA backend: hand-written kernels for every stage of the renderer.

`rasterize` is a drop-in replacement for render_ref.rasterize, and `render` /
`render_params` replace their render_ref counterparts, with projection, covariance and
SH color fused into one kernel per splat.

The extension is compiled on first use (needs nvcc and a matching CUDA toolkit) and
cached under ~/.cache/torch_extensions.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from .gaussians import Gaussians
from .scene import Camera

_ext = None


def _load():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        src = Path(__file__).parent / "csrc"
        _ext = load(
            name="splatforge_cuda",
            sources=[str(src / f) for f in ("ext.cpp", "rasterize.cu", "preprocess.cu")],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            extra_cflags=["-O3"],
            verbose=os.environ.get("SPLATFORGE_VERBOSE_BUILD") == "1",
        )
    return _ext


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means2d, conics, colors, opacities, depths, radii, width, height, bg):
        ext = _load()
        means2d, conics, colors = means2d.contiguous(), conics.contiguous(), colors.contiguous()
        opacities, depths, bg = opacities.contiguous(), depths.contiguous(), bg.contiguous()
        rgb, alpha, depth, final_T, n_contrib, point_list, ranges = ext.rasterize_forward(
            means2d, conics, colors, opacities, depths, radii.int().contiguous(), width, height, bg
        )
        ctx.save_for_backward(
            means2d, conics, colors, opacities, depths, bg, point_list, ranges, final_T, n_contrib
        )
        ctx.size = (width, height)
        return rgb, alpha, depth

    @staticmethod
    def backward(ctx, g_rgb, g_alpha, g_depth):
        width, height = ctx.size
        d_xy, d_conics, d_colors, d_opac, d_depths = _load().rasterize_backward(
            *ctx.saved_tensors, width, height,
            g_rgb.contiguous(), g_alpha.contiguous(), g_depth.contiguous(),
        )
        return d_xy, d_conics, d_colors, d_opac, d_depths, None, None, None, None


def rasterize(means2d, conics, colors, opacities, depths, radii, width, height, bg):
    """Same signature and outputs as render_ref.rasterize."""
    return _Rasterize.apply(means2d, conics, colors, opacities, depths, radii, width, height, bg)


class _Preprocess(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, scales, quats, sh, cam: Camera, degree: int):
        means, scales = means.contiguous(), scales.contiguous()
        quats, sh = quats.contiguous(), sh.contiguous()
        cam_args = (cam.R, cam.t, cam.center, cam.fx, cam.fy, cam.cx, cam.cy, cam.width,
                    cam.height, degree)
        means2d, conics, depths, radii, colors, clamped = _load().preprocess_forward(
            means, scales, quats, sh, *cam_args
        )
        ctx.save_for_backward(means, scales, quats, sh, radii, clamped)
        ctx.cam_args = cam_args
        ctx.mark_non_differentiable(radii)
        return means2d, conics, depths, radii, colors

    @staticmethod
    def backward(ctx, g_means2d, g_conics, g_depths, _g_radii, g_colors):
        means, scales, quats, sh, radii, clamped = ctx.saved_tensors
        d_means, d_scales, d_quats, d_sh = _load().preprocess_backward(
            means, scales, quats, sh, *ctx.cam_args, radii, clamped,
            g_means2d.contiguous(), g_conics.contiguous(), g_depths.contiguous(),
            g_colors.contiguous(),
        )
        return d_means, d_scales, d_quats, d_sh, None, None


def render_params(means, scales, quats, opacities, sh, cam: Camera, bg=None, sh_degree: int = 3):
    """Same contract as render_ref.render_params, fully on the CUDA kernels."""
    if bg is None:
        bg = torch.zeros(3, device=means.device)
    means2d, conics, depths, radii, colors = _Preprocess.apply(
        means, scales, quats, sh, cam, sh_degree
    )
    rgb, alpha, depth = rasterize(
        means2d, conics, colors, opacities, depths, radii, cam.width, cam.height, bg
    )
    return {"rgb": rgb, "alpha": alpha, "depth": depth, "means2d": means2d, "radii": radii}


def render(gaussians: Gaussians, cam: Camera, bg=None, sh_degree: int | None = None) -> dict:
    if sh_degree is None:
        sh_degree = gaussians.active_sh_degree
    return render_params(
        gaussians.means, gaussians.scales, gaussians.quats, gaussians.opacities, gaussians.sh,
        cam, bg, sh_degree,
    )
