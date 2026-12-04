"""Package a trained run for the web viewer.

    python scripts/export_web.py outputs/truck --id truck --title Truck

Writes web/public/scenes/<id>/{scene.sfg.gz, manifest.json} and adds the scene to
web/public/scenes/index.json. Every number shown in the viewer comes from the run's
own log, nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from splatforge import colmap, webformat
from splatforge.gaussians import Gaussians

sys.path.insert(0, str(Path(__file__).parent))
from export_site import PAPER  # noqa: E402

CREDITS = {
    "tandt": "Scene photos: Tanks and Temples (Knapitsch et al., 2017), as preprocessed by "
    "Kerbl et al. for 3D Gaussian Splatting.",
    "db": "Scene photos: Deep Blending (Hedman et al., 2018), as preprocessed by Kerbl et al. "
    "for 3D Gaussian Splatting.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="training output dir with point_cloud.ply, log.json, config.json")
    ap.add_argument("--id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--web", default="web/public/scenes")
    ap.add_argument("--codebook", type=int, default=4096)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    log = json.loads((run / "log.json").read_text())
    final = log[-1]
    scene_dir = Path(cfg["scene"])

    out = Path(args.web) / args.id
    out.mkdir(parents=True, exist_ok=True)

    g = Gaussians.load_ply(run / "point_cloud.ply")
    if torch.cuda.is_available():
        g = g.cuda()
    raw = out / "scene.sfg"
    info = webformat.export(g, raw, codebook_size=args.codebook)
    np.save(run / "web_order.npy", info["file_order"])  # lets per-splat extras follow the file
    with open(raw, "rb") as src, gzip.open(out / "scene.sfg.gz", "wb", compresslevel=9) as dst:
        shutil.copyfileobj(src, dst)
    raw.unlink()
    gz_mb = (out / "scene.sfg.gz").stat().st_size / 2**20
    ply_mb = (run / "point_cloud.ply").stat().st_size / 2**20

    cams, images, _ = colmap.read_model(scene_dir / "sparse" / "0")
    cam_list, centers, ups = [], [], []
    for im in sorted(images.values(), key=lambda im: im.name):
        c = cams[im.camera_id]
        fx, fy, cx, cy = c.intrinsics()
        R = im.rotation()
        cam_list.append({"R": R.flatten().round(6).tolist(), "t": im.tvec.round(6).tolist(),
                         "fy": round(float(fy), 3), "height": int(c.height),
                         "width": int(c.width)})
        centers.append(-R.T @ im.tvec)
        ups.append(-R[1])  # camera "up" is minus its y axis
    centers = np.array(centers)
    up = np.mean(ups, 0)
    up /= np.linalg.norm(up)

    means = g.means.detach().cpu().numpy()
    d = np.linalg.norm(means - centers.mean(0), axis=1)
    rig = float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    scale = max(rig, float(np.percentile(d, 50)))
    far = float(np.percentile(d, 99.5) + rig) * 1.5

    # depth view colormap range: what the first capture camera actually sees
    first = sorted(images.values(), key=lambda im: im.name)[0]
    z = (means @ first.rotation().T + first.tvec)[:, 2]
    z = z[z > 0.2]
    depth_range = [round(float(np.percentile(z, 5)), 3), round(float(np.percentile(z, 95)), 3)]

    minutes = final["seconds"] / 60
    n_test = (len(images) - 1) // 8 + 1
    gpu = cfg.get("gpu") or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "GPU")
    facts = [
        ["Splats", f"{info['splats']:,}"],
        ["Training", f"{minutes:.0f} min", f"on a {gpu}"],
        ["Test PSNR", f"{final['psnr']:.2f} dB", f"on {n_test} held-out photos"],
        ["Test SSIM", f"{final['ssim']:.3f}"],
    ]
    if args.id in PAPER:
        p = PAPER[args.id]
        facts.append(["Original paper", f"{p['psnr']:.2f} dB, SSIM {p['ssim']:.3f}",
                      "on an NVIDIA A6000"])
    facts += [
        ["Download", f"{gz_mb:.1f} MB", f"from a {ply_mb:.0f} MB PLY"],
    ]
    if "lpips" in final:
        facts.insert(4, ["Test LPIPS", f"{final['lpips']:.3f}"])

    manifest = {
        "title": args.title,
        "file": "scene.sfg.gz",
        "splats": info["splats"],
        "sh_degree": info["sh_degree"],
        "up": up.round(6).tolist(),
        "near": 0.2,
        "far": round(far, 3),
        "scale": round(scale, 4),
        "depth_range": depth_range,
        "cameras": cam_list,
        "facts": facts,
        "stats": {
            "download_bytes": (out / "scene.sfg.gz").stat().st_size,
            "ply_bytes": (run / "point_cloud.ply").stat().st_size,
            "train_views": len(images) - n_test,
            "test_views": n_test,
            "train_seconds": final["seconds"],
        },
        "credit": CREDITS.get(scene_dir.parent.name, ""),
    }
    (out / "manifest.json").write_text(json.dumps(manifest))

    index_path = Path(args.web) / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    index = [s for s in index if s["id"] != args.id] + [{"id": args.id, "title": args.title}]
    index_path.write_text(json.dumps(index, indent=2))
    print(f"{args.id}: {info['splats']:,} splats, {gz_mb:.1f} MB gzipped (PLY {ply_mb:.0f} MB), "
          f"SH codebook error {info['sh_mean_abs_error']:.4f}")


if __name__ == "__main__":
    main()
