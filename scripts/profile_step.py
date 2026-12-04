"""Time each stage of one training step with CUDA events.

    python scripts/profile_step.py outputs/run/point_cloud.ply data/tandt/truck --downscale 4
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import torch

from splatforge import cuda
from splatforge.gaussians import Gaussians
from splatforge.losses import photometric_loss
from splatforge.scene import load_scene


class Timer:
    def __init__(self):
        self.times = defaultdict(list)

    def __call__(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.a = torch.cuda.Event(enable_timing=True)
                self.b = torch.cuda.Event(enable_timing=True)
                self.a.record()

            def __exit__(self, *exc):
                self.b.record()
                torch.cuda.synchronize()
                timer.times[name].append(self.a.elapsed_time(self.b))

        return _Ctx()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--downscale", type=float, default=4)
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()

    scene = load_scene(args.scene, downscale=args.downscale, max_images=10)
    g = Gaussians.load_ply(args.ply).cuda()
    opt = torch.optim.Adam(g.parameters(), lr=1e-4, eps=1e-15, fused=True)
    bg = torch.zeros(3, device="cuda")
    t = Timer()
    print(f"{len(g)} gaussians, {scene.train_cameras[0].width}x{scene.train_cameras[0].height}")

    for step in range(args.steps + 5):
        if step == 5:
            t.times.clear()
        cam = scene.train_cameras[step % len(scene.train_cameras)].to("cuda")
        gt = scene.train_images[step % len(scene.train_images)].cuda().float() / 255
        with t("total"):
            with t("forward"):
                out = cuda.render(g, cam, bg=bg, sh_degree=3)
            with t("loss"):
                loss = photometric_loss(out["rgb"], gt)
            with t("backward"):
                loss.backward()
            with t("adam"):
                opt.step()
                opt.zero_grad(set_to_none=True)

    for k, v in t.times.items():
        print(f"{k:>10}: {sum(v) / len(v):7.2f} ms")


if __name__ == "__main__":
    main()
