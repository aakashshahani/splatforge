"""CUDA rasterizer: a drop-in replacement for render_ref.rasterize.

The extension is compiled on first use (needs nvcc and a matching CUDA toolkit) and
cached under ~/.cache/torch_extensions.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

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
            sources=[str(src / "rasterize.cu")],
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
