"""Score a trained scene on its held-out views: PSNR, SSIM and LPIPS (VGG), plus render speed.

    python scripts/evaluate.py outputs/truck

Uses the same protocol as the 3DGS paper: every 8th image (sorted by name) is a test
view, metrics are averaged over them. Results are written to <run>/metrics.json and
merged into the last entry of <run>/log.json so the web export picks them up.

LPIPS is reported two ways. `lpips_paper` scores the render rounded to 8 bits, with images
in [0, 1], which is what the 3DGS authors' render.py (saves PNGs) and metrics.py do, so it
is the one to compare with the paper. `lpips` feeds the unrounded render in [-1, 1], the
range the lpips package documents; it comes out higher on the same images.

    python scripts/evaluate.py outputs/truck --out outputs/truck/metrics_rescored.json

re-scores a finished run into a separate file and leaves metrics.json and log.json alone.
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
    ap.add_argument("--out", help="write metrics here instead of <run>/metrics.json, "
                                  "and leave log.json untouched")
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
            to_01 = lambda x: x.permute(2, 0, 1)[None]  # noqa: E731
            rows.append({
                "name": cam.name,
                "psnr": psnr(pred, gt).item(),
                "ssim": ssim(pred, gt).item(),
                "lpips": lp(to_01(pred) * 2 - 1, to_01(gt) * 2 - 1).item(),
                # the authors save renders as 8-bit PNGs (rounded) and score those
                "lpips_paper": lp(to_01((pred * 255).round() / 255), to_01(gt)).item(),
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

    keys = ("psnr", "ssim", "lpips", "lpips_paper")
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary.update({"views": len(rows), "gaussians": len(g), "render_fps": fps,
                    "resolution": [cam.width, cam.height]})
    out = Path(args.out) if args.out else run / "metrics.json"
    out.write_text(json.dumps({"summary": summary, "per_view": rows}, indent=2))

    log_path = run / "log.json"
    if log_path.exists() and not args.out:
        log = json.loads(log_path.read_text())
        log[-1].update({k: summary[k] for k in ("psnr", "ssim", "lpips")})
        log_path.write_text(json.dumps(log, indent=2))

    print(f"{run.name}: PSNR {summary['psnr']:.2f}  SSIM {summary['ssim']:.3f}  "
          f"LPIPS {summary['lpips']:.3f}  LPIPS(paper) {summary['lpips_paper']:.3f}  "
          f"over {len(rows)} views, {len(g):,} gaussians, "
          f"{fps:.0f} fps at {cam.width}x{cam.height}")


if __name__ == "__main__":
    main()
