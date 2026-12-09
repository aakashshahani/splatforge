"""Time a full training step for each stage of the renderer's development.

    python scripts/bench_step.py outputs/truck --old-rev 2af37af

Variants, all on the same trained model at full resolution:
  1. hand-written CUDA rasterizer, projection + SH color through PyTorch autograd
  2. fused CUDA preprocess kernel (projection, covariance, color + analytic backward),
     with the rasterizer backward as of --old-rev (one atomic per thread)
  3. current code: warp-level gradient reduction in the rasterizer backward

A step is forward + loss + backward + Adam, averaged over --steps steps after warm-up.
Writes outputs/bench.json for the site.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from splatforge import cuda, render_ref
from splatforge.gaussians import Gaussians
from splatforge.losses import photometric_loss
from splatforge.scene import load_scene


def build_from_rev(rev: str):
    """Compile the CUDA extension from the sources at a git revision."""
    tmp = Path(tempfile.mkdtemp())
    for f in ("ext.cpp", "rasterize.cu", "preprocess.cu"):
        src = subprocess.run(["git", "show", f"{rev}:splatforge/csrc/{f}"], check=True,
                             capture_output=True, text=True).stdout
        (tmp / f).write_text(src)
    return load(name=f"splatforge_cuda_{rev}", sources=[str(tmp / f) for f in
                ("ext.cpp", "rasterize.cu", "preprocess.cu")],
                extra_cuda_cflags=["-O3", "--use_fast_math"], extra_cflags=["-O3"])


def time_steps(g, scene, render_fn, steps: int) -> float:
    opt = torch.optim.Adam(g.parameters(), lr=1e-6, eps=1e-15)
    bg = torch.zeros(3, device="cuda")
    n = len(scene.train_cameras)
    times = []
    for i in range(steps + 10):
        cam = scene.train_cameras[i % n].to("cuda")
        gt = scene.train_images[i % n].cuda().float() / 255
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = render_fn(g, cam, bg)
        loss = photometric_loss(out["rgb"], gt)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if i >= 10:
            times.append(time.perf_counter() - t0)
    return 1000 * sum(times) / len(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--old-rev", required=True, help="commit with the pre-warp-reduction kernel")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", default="outputs/bench.json")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    scene = load_scene(cfg["scene"], downscale=cfg["downscale"], test_every=0, max_images=40)
    cam0 = scene.train_cameras[0]

    def fresh():
        g = Gaussians.load_ply(run / "point_cloud.ply").cuda()
        return g

    def autograd_path(g, cam, bg):
        return render_ref.render_params(g.means, g.scales, g.quats, g.opacities, g.sh, cam, bg,
                                        3, rasterizer=cuda.rasterize)

    def fused_path(g, cam, bg):
        return cuda.render(g, cam, bg=bg, sh_degree=3)

    results = []
    current = cuda._load()

    cuda._ext = build_from_rev(args.old_rev)
    g = fresh()
    ms_autograd = time_steps(g, scene, autograd_path, args.steps)
    ms_fused_old = time_steps(g, scene, fused_path, args.steps)
    cuda._ext = current
    ms_now = time_steps(g, scene, fused_path, args.steps)
    n = len(g)
    del g

    results = [
        {"label": "CUDA rasterizer, PyTorch autograd for projection and color", "ms": ms_autograd,
         "detail": "Hand-written tile rasterizer, but projecting each splat and computing its "
                   "color ran as hundreds of small PyTorch operations."},
        {"label": "Fused projection, shape and color kernel", "ms": ms_fused_old,
         "detail": "One CUDA kernel per splat for projection, 3D shape and color, with a "
                   "hand-derived backward pass."},
        {"label": "Warp-level gradient reduction", "ms": ms_now,
         "detail": "The backward rasterizer sums each splat's gradients across 32 threads "
                   "before writing, instead of 32 separate atomic writes."},
    ]
    gpu = torch.cuda.get_device_name(0)
    note = (f"One full training step (render, loss, backward, optimizer) on {n / 1e6:.2f} million "
            f"splats at {cam0.width}×{cam0.height}, averaged over {args.steps} steps on an {gpu}.")
    Path(args.out).write_text(json.dumps({"gpu": gpu, "splats": n, "variants": results,
                                          "note": note}, indent=2))
    for r in results:
        print(f"{r['ms']:8.1f} ms  {r['label']}")


if __name__ == "__main__":
    main()
