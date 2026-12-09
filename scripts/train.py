"""Fit Gaussians to a scene.

    python scripts/train.py data/tandt/truck --downscale 2 --iters 30000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from splatforge import render_ref
from splatforge.densify import Densifier, DensifyConfig
from splatforge.gaussians import Gaussians
from splatforge.losses import photometric_loss, psnr, ssim
from splatforge.scene import load_scene


def make_optimizer(g: Gaussians, extent: float, cfg) -> torch.optim.Adam:
    groups = [
        {"params": [g.means], "lr": cfg.lr_means * extent, "name": "means"},
        {"params": [g.sh_dc], "lr": cfg.lr_sh, "name": "sh_dc"},
        {"params": [g.sh_rest], "lr": cfg.lr_sh / 20, "name": "sh_rest"},
        {"params": [g.opacity_logits], "lr": cfg.lr_opacity, "name": "opacity"},
        {"params": [g.log_scales], "lr": cfg.lr_scales, "name": "scales"},
        {"params": [g.quats], "lr": cfg.lr_quats, "name": "quats"},
    ]
    return torch.optim.Adam(groups, lr=0.0, eps=1e-15, fused=torch.cuda.is_available())


def means_lr(step: int, total: int, extent: float, cfg) -> float:
    """Log-linear decay of the position learning rate over training.

    Positions are scaled by the scene's extent, so the same settings work for a
    tabletop and a street. Everything else keeps a constant rate, as in the paper.
    """
    t = min(step / max(total, 1), 1.0)
    lr0, lr1 = cfg.lr_means * extent, cfg.lr_means_final * extent
    return math.exp((1 - t) * math.log(lr0) + t * math.log(lr1))


def to_image(x: torch.Tensor) -> np.ndarray:
    return (x.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def depth_to_image(depth: torch.Tensor, alpha: torch.Tensor) -> np.ndarray:
    d = depth / alpha.clamp_min(1e-6)
    valid = alpha > 0.5
    if valid.any():
        lo, hi = torch.quantile(d[valid], 0.02), torch.quantile(d[valid], 0.98)
        d = ((d - lo) / (hi - lo + 1e-8)).clamp(0, 1)
    d = (1 - d) * valid
    return to_image(d[..., None].expand(*d.shape, 3))


@torch.no_grad()
def evaluate(g: Gaussians, cams, images, device, bg, render) -> dict:
    p, s = [], []
    for cam, img in zip(cams, images):
        out = render(g, cam.to(device), bg=bg)
        gt = img.to(device).float() / 255
        pred = out["rgb"].clamp(0, 1)
        p.append(psnr(pred, gt).item())
        s.append(ssim(pred, gt).item())
    return {"psnr": float(np.mean(p)), "ssim": float(np.mean(s))} if p else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--downscale", type=float, default=2,
                    help="1 trains at full resolution, as reproduce.sh does")
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--stop-after", type=int, default=0,
                    help="end early at this step, keeping the --iters schedule (for A/B runs)")
    ap.add_argument("--renderer", choices=["cuda", "ref"], default="cuda")
    ap.add_argument("--sh-every", type=int, default=1000, help="raise SH degree every N steps")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--timelapse-every", type=int, default=0, help="save a frame every N steps")
    ap.add_argument("--no-densify", action="store_true")
    ap.add_argument("--max-gaussians", type=int, default=2_500_000,
                    help="splat cap; 2.5M fits most scenes in 4 GB, see reproduce.sh")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--white-bg", action="store_true")
    ap.add_argument("--lr-means", type=float, default=1.6e-4)
    ap.add_argument("--lr-means-final", type=float, default=1.6e-6)
    ap.add_argument("--lr-sh", type=float, default=2.5e-3)
    ap.add_argument("--lr-opacity", type=float, default=2.5e-2)
    ap.add_argument("--lr-scales", type=float, default=5e-3)
    ap.add_argument("--lr-quats", type=float, default=1e-3)
    cfg = ap.parse_args()

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.renderer == "cuda":
        from splatforge import cuda

        render = cuda.render
    else:
        render = render_ref.render
    out_dir = Path(cfg.out)
    (out_dir / "previews").mkdir(parents=True, exist_ok=True)
    if cfg.timelapse_every:
        (out_dir / "timelapse").mkdir(exist_ok=True)

    scene = load_scene(cfg.scene, downscale=cfg.downscale)
    w0, h0 = scene.train_cameras[0].width, scene.train_cameras[0].height
    print(
        f"{len(scene.train_cameras)} train / {len(scene.test_cameras)} test views at {w0}x{h0}, "
        f"{len(scene.points)} SfM points, extent {scene.extent:.2f}"
    )

    # start from the sparse SfM points: one small round splat per point
    g = Gaussians.from_points(scene.points, scene.colors).to(device)
    opt = make_optimizer(g, scene.extent, cfg)
    densifier = None
    if not cfg.no_densify:
        densifier = Densifier(g, opt, scene.extent, DensifyConfig(max_gaussians=cfg.max_gaussians))
    bg = torch.ones(3, device=device) if cfg.white_bg else torch.zeros(3, device=device)
    view_cam = (scene.test_cameras or scene.train_cameras)[0].to(device)
    view_img = (scene.test_images or scene.train_images)[0]

    log = []
    order: list[int] = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    last_step = min(cfg.iters, cfg.stop_after) if cfg.stop_after else cfg.iters
    bar = tqdm(range(1, last_step + 1), dynamic_ncols=True)
    for step in bar:
        for group in opt.param_groups:
            if group["name"] == "means":
                group["lr"] = means_lr(step, cfg.iters, scene.extent, cfg)
        if step % cfg.sh_every == 0:
            g.step_sh_degree()

        # every training photo once per epoch, in random order
        if not order:
            order = list(range(len(scene.train_cameras)))
            random.shuffle(order)
        i = order.pop()
        cam = scene.train_cameras[i].to(device)
        gt = scene.train_images[i].to(device, non_blocking=True).float() / 255

        out = render(g, cam, bg=bg)
        # densification decides where to add splats from how hard each one is being pulled
        # around on screen, so keep the gradient of the projected centers
        out["means2d"].retain_grad()
        loss = photometric_loss(out["rgb"], gt)
        loss.backward()

        if densifier is not None:
            densifier.observe(out["means2d"], out["radii"], cam.width, cam.height)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 50 == 0:
            bar.set_postfix(loss=f"{loss.item():.4f}", n=f"{len(g)/1e6:.2f}M",
                            mem=f"{torch.cuda.max_memory_allocated()/2**30:.2f}G")
        # the first couple of thousand steps change the most, so snapshot them 10x as often
        early = step <= 2000 and step % max(1, cfg.timelapse_every // 10) == 0
        if cfg.timelapse_every and (step % cfg.timelapse_every == 0 or step == 1 or early):
            with torch.no_grad():
                o = render(g, view_cam, bg=bg)
            Image.fromarray(to_image(o["rgb"])).save(out_dir / "timelapse" / f"{step:06d}.jpg",
                                                     quality=92)
        if step % cfg.eval_every == 0 or step == last_step:
            metrics = evaluate(g, scene.test_cameras, scene.test_images, device, bg, render)
            entry = {"step": step, "loss": loss.item(), "gaussians": len(g),
                     "seconds": time.time() - t0,
                     "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30, **metrics}
            log.append(entry)
            tqdm.write(f"step {step}: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float)
                                                     else f"{k} {v}" for k, v in entry.items()))
            with torch.no_grad():
                o = render(g, view_cam, bg=bg)
            strip = np.concatenate(
                [view_img.numpy(), to_image(o["rgb"]), depth_to_image(o["depth"], o["alpha"])], 1
            )
            Image.fromarray(strip).save(out_dir / "previews" / f"{step:06d}.png")

        # densify last, so evals and timelapse frames never land right after an opacity reset
        if densifier is not None:
            info = densifier.step(step, white_bg=cfg.white_bg)
            if "total" in info and step % 1000 == 0:
                tqdm.write(f"step {step}: {info}")

    (out_dir / "log.json").write_text(json.dumps(log, indent=2))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    meta = {**vars(cfg), "gpu": gpu}
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2))
    g.save_ply(out_dir / "point_cloud.ply")
    print(f"done in {time.time() - t0:.0f}s: {log[-1]}")


if __name__ == "__main__":
    main()
