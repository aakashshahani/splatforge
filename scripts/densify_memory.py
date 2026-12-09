"""Peak GPU memory during one densify_and_prune call, for the current code or an old revision.

    python scripts/densify_memory.py --splats 1500000              # current densify.py
    python scripts/densify_memory.py --splats 1500000 --rev 65bc9ab  # before host staging

Builds synthetic degree-3 splats with a populated Adam state, marks about 10% of them as
over the gradient threshold (half small enough to clone, half big enough to split) and
reports the peak allocated memory against what was allocated before and after the step.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import types
from pathlib import Path

import torch

from splatforge.gaussians import Gaussians

ROOT = Path(__file__).resolve().parents[1]


def densify_module(rev: str | None) -> types.ModuleType:
    if rev:
        src = subprocess.check_output(["git", "show", f"{rev}:splatforge/densify.py"],
                                      cwd=ROOT, text=True)
    else:
        src = (ROOT / "splatforge" / "densify.py").read_text()
    src = src.replace("from .gaussians", "from splatforge.gaussians")
    mod = types.ModuleType(f"densify_{rev or 'current'}")
    sys.modules[mod.__name__] = mod  # dataclasses look the module up by name
    exec(compile(src, f"densify@{rev or 'current'}", "exec"), mod.__dict__)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splats", type=int, default=1_500_000)
    ap.add_argument("--rev", help="git revision of splatforge/densify.py to measure")
    args = ap.parse_args()
    mod, n, dev = densify_module(args.rev), args.splats, "cuda"

    torch.manual_seed(0)
    small = torch.rand(n, 1, device=dev) < 0.5
    g = Gaussians(
        means=torch.randn(n, 3, device=dev),
        log_scales=torch.where(small, -6.0, -3.0).expand(n, 3).clone(),
        quats=torch.randn(n, 4, device=dev),
        opacity_logits=torch.zeros(n, 1, device=dev),
        sh_dc=torch.randn(n, 1, 3, device=dev),
        sh_rest=torch.randn(n, 15, 3, device=dev) * 0.1,
    )
    opt = torch.optim.Adam([{"params": [p], "lr": 1e-3} for p in g.parameters()], eps=1e-15,
                           fused=True)
    for p in g.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    opt.step()  # so every parameter has its two Adam moments, as in training
    for p in g.parameters():
        p.grad = None

    d = mod.Densifier(g, opt, extent=1.0, cfg=mod.DensifyConfig(max_gaussians=10 * n))
    d.grad_accum = torch.where(torch.rand(n, device=dev) < 0.1, 1.0, 0.0)
    d.denom = torch.ones(n, device=dev)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    info = d.densify_and_prune(prune_big=False)
    torch.cuda.synchronize()
    peak, after = torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated()
    print(f"{args.rev or 'current'}: {n:,} splats, before {before / 1e9:.2f} GB, "
          f"peak {peak / 1e9:.2f} GB, after {after / 1e9:.2f} GB, "
          f"spike above the end state {(peak - max(before, after)) / 1e9:.2f} GB, {info}")


if __name__ == "__main__":
    main()
