"""Score a trained scene on its held-out views: PSNR, SSIM and LPIPS (VGG), plus render speed.

    python scripts/evaluate.py outputs/truck

Uses the same protocol as the 3DGS paper: every 8th image (sorted by name) is a test
view, metrics are averaged over them. Results are written to <run>/metrics.json and
merged into the last entry of <run>/log.json so the web export picks them up.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from splatforge import cuda
from splatforge.gaussians import Gaussians
from splatforge.losses import psnr, ssim
from splatforge.scene import load_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--save-renders", action="store_true")
    args = ap.parse_args()

    import lpips

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    scene = load_scene(cfg["scene"], downscale=cfg["downscale"])
    g = Gaussians.load_ply(run / "point_cloud.ply").cuda()
    bg = torch.ones(3, device="cuda") if cfg.get("white_bg") else torch.zeros(3, device="cuda")
    lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()

    if args.save_renders:
        (run / "renders").mkdir(exist_ok=True)

    rows = []
    with torch.no_grad():
        for cam, img in zip(scene.test_cameras, scene.test_images):
            cam = cam.to("cuda")
            gt = img.cuda().float() / 255
            pred = cuda.render(g, cam, bg=bg)["rgb"].clamp(0, 1)
            to_nchw = lambda x: x.permute(2, 0, 1)[None] * 2 - 1  # noqa: E731
            rows.append({
                "name": cam.name,
                "psnr": psnr(pred, gt).item(),
                "ssim": ssim(pred, gt).item(),
                "lpips": lp(to_nchw(pred), to_nchw(gt)).item(),
            })
            if args.save_renders:
                out = (pred.cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(np.concatenate([img.numpy(), out], 1)).save(
                    run / "renders" / f"{Path(cam.name).stem}.png")

        # render speed at the training resolution, after warm-up
        cam = scene.test_cameras[0].to("cuda")
        for _ in range(10):
            cuda.render(g, cam, bg=bg)
        torch.cuda.synchronize()
        t0, n = time.perf_counter(), 100
        for _ in range(n):
            cuda.render(g, cam, bg=bg)
        torch.cuda.synchronize()
        fps = n / (time.perf_counter() - t0)

    summary = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "lpips")}
    summary.update({"views": len(rows), "gaussians": len(g), "render_fps": fps,
                    "resolution": [cam.width, cam.height]})
    (run / "metrics.json").write_text(json.dumps({"summary": summary, "per_view": rows}, indent=2))

    log_path = run / "log.json"
    if log_path.exists():
        log = json.loads(log_path.read_text())
        log[-1].update({k: summary[k] for k in ("psnr", "ssim", "lpips")})
        log_path.write_text(json.dumps(log, indent=2))

    print(f"{run.name}: PSNR {summary['psnr']:.2f}  SSIM {summary['ssim']:.3f}  "
          f"LPIPS {summary['lpips']:.3f}  over {len(rows)} views, {len(g):,} gaussians, "
          f"{fps:.0f} fps at {cam.width}x{cam.height}")


if __name__ == "__main__":
    main()
