"""Build the story page's data and images from finished runs.

    python scripts/export_site.py --hero truck --runs truck train playroom drjohnson

Expects, for each run id, outputs/<id>/ with metrics.json (scripts/evaluate.py
--save-renders) and a web export in web/public/scenes/<id>/ (scripts/export_web.py).
Step-time numbers come from outputs/bench.json (scripts/bench_step.py).
Writes web/public/story/data.json plus resized images under web/public/story/.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

# Per-scene "Ours-30K" results from Kerbl et al. 2023, arXiv:2308.04079,
# Table 7 (SSIM) and Table 8 (PSNR).
PAPER = {
    "truck": {"psnr": 25.187, "ssim": 0.879},
    "train": {"psnr": 21.097, "ssim": 0.802},
    "drjohnson": {"psnr": 28.766, "ssim": 0.899},
    "playroom": {"psnr": 30.044, "ssim": 0.906},
}
DATASET = {"truck": "Tanks and Temples", "train": "Tanks and Temples",
           "drjohnson": "Deep Blending", "playroom": "Deep Blending"}
TITLES = {"truck": "Truck", "train": "Train", "drjohnson": "Dr Johnson", "playroom": "Playroom"}


def save_jpg(im: Image.Image, path: Path, width: int, quality: int = 80):
    h = round(im.height * width / im.width)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.resize((width, h), Image.Resampling.LANCZOS).save(path, quality=quality, optimize=True,
                                                         progressive=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", default="truck")
    ap.add_argument("--runs", nargs="+", default=["truck"])
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--web", default="web/public")
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--compare-views", type=int, default=5)
    ap.add_argument("--assets", default="assets", help="where README images go ('' to skip)")
    args = ap.parse_args()

    outputs, web = Path(args.outputs), Path(args.web)
    story = web / "story"
    if story.exists():
        shutil.rmtree(story)
    story.mkdir(parents=True)

    results, manifests, gallery = [], {}, []
    for rid in args.runs:
        run = outputs / rid
        metrics = json.loads((run / "metrics.json").read_text())["summary"]
        log = json.loads((run / "log.json").read_text())
        manifest = json.loads((web / "scenes" / rid / "manifest.json").read_text())
        manifests[rid] = manifest
        stats = manifest["stats"]
        results.append({
            "scene": TITLES.get(rid, rid), "dataset": DATASET.get(rid, ""),
            "psnr": metrics["psnr"], "ssim": metrics["ssim"], "lpips": metrics["lpips"],
            "paper_psnr": PAPER[rid]["psnr"], "paper_ssim": PAPER[rid]["ssim"],
            "minutes": log[-1]["seconds"] / 60, "splats": manifest["splats"],
            "mb": stats["download_bytes"] / 2**20,
        })
        # gallery tile: the render of a held-out view from the middle of the sequence
        views = json.loads((run / "metrics.json").read_text())["per_view"]
        stem = Path(views[len(views) // 2]["name"]).stem
        pair = Image.open(run / "renders" / f"{stem}.png").convert("RGB")
        half = pair.crop((pair.width // 2, 0, pair.width, pair.height))
        save_jpg(half, web / f"story/{rid}/thumb.jpg", 720, 82)
        gallery.append({"id": rid, "title": TITLES.get(rid, rid), "dataset": DATASET.get(rid, ""),
                        "thumb": f"story/{rid}/thumb.jpg", "splats": manifest["splats"],
                        "psnr": metrics["psnr"]})

    hero_run = outputs / args.hero
    hm = manifests[args.hero]
    cfg = json.loads((hero_run / "config.json").read_text())

    # training timelapse: log-spaced frames, since most change happens early
    files = sorted((hero_run / "timelapse").glob("*.jpg"))
    steps = np.array([int(f.stem) for f in files])
    targets = np.geomspace(max(steps.min(), 1), steps.max(), args.frames)
    picks = sorted({int(np.abs(steps - t).argmin()) for t in targets})
    frames = []
    for i in picks:
        rel = f"story/{args.hero}/t/{steps[i]:06d}.jpg"
        save_jpg(Image.open(files[i]).convert("RGB"), web / rel, 960, 78)
        frames.append({"step": int(steps[i]), "src": rel})

    # real vs rendered: evenly spaced held-out views, not hand-picked
    per_view = json.loads((hero_run / "metrics.json").read_text())["per_view"]
    idx = np.linspace(0, len(per_view) - 1, args.compare_views).round().astype(int)
    compare = []
    for i in sorted(set(idx.tolist())):
        v = per_view[i]
        stem = Path(v["name"]).stem
        pair = Image.open(hero_run / "renders" / f"{stem}.png").convert("RGB")
        w = pair.width // 2
        photo, render = pair.crop((0, 0, w, pair.height)), pair.crop((w, 0, 2 * w, pair.height))
        save_jpg(photo, web / f"story/{args.hero}/cmp/{stem}_photo.jpg", 1280, 86)
        save_jpg(render, web / f"story/{args.hero}/cmp/{stem}_render.jpg", 1280, 86)
        compare.append({"name": stem, "photo": f"story/{args.hero}/cmp/{stem}_photo.jpg",
                        "render": f"story/{args.hero}/cmp/{stem}_render.jpg", "psnr": v["psnr"]})

    cap = cfg.get("max_gaussians", 0)
    peak = max(e["gaussians"] for rid in args.runs
               for e in json.loads((outputs / rid / "log.json").read_text()))
    cap_text = (f"with a cap of {cap / 1e6:.1f} million splats, which "
                + ("was reached" if peak >= cap else "none of these scenes reached"))

    # link-preview image: a hero-scene render cropped to 1200x630
    if compare:
        im = Image.open(web / compare[len(compare) // 2]["render"]).convert("RGB")
        w, h = 1200, 630
        scale = max(w / im.width, h / im.height)
        size = (round(im.width * scale), round(im.height * scale))
        im = im.resize(size, Image.Resampling.LANCZOS)
        left, top = (im.width - w) // 2, (im.height - h) // 2
        im.crop((left, top, left + w, top + h)).save(story / "og.jpg", quality=86, optimize=True)

    bench = json.loads((outputs / "bench.json").read_text())
    gpu = cfg.get("gpu") or bench.get("gpu", "GPU")
    hero_res = results[args.runs.index(args.hero)]

    data = {
        "gpu": gpu,
        "hero": {"scene": args.hero, "photos": hm["stats"]["train_views"], "splats": hm["splats"]},
        "compression": hm["stats"]["ply_bytes"] / hm["stats"]["download_bytes"],
        "timelapse": {
            "frames": frames,
            "caption": f"{TITLES[args.hero]}, rendered from a held-out viewpoint during training. "
                       f"Final test PSNR {hero_res['psnr']:.2f} dB after "
                       f"{hero_res['minutes']:.0f} minutes on an {gpu}.",
        },
        "compare": compare,
        "scenes": gallery,
        "profile": bench["variants"],
        "profile_note": bench["note"],
        "results": results,
        "results_note": (
            f"splatforge numbers: trained for 30,000 steps on an {gpu} with 4 GB of memory, "
            f"at the resolution the dataset ships with, {cap_text}. Paper "
            "numbers: the authors' per-scene results (Tables 7 and 8 of arXiv:2308.04079), "
            "trained on an NVIDIA A6000."
        ),
    }
    (story / "data.json").write_text(json.dumps(data, indent=2))

    # recorded clips double as the page's fallback for browsers without WebGPU
    for clip in ("flythrough.webp", "search.webp"):
        src = Path(args.assets or "assets") / clip
        if src.exists():
            shutil.copy(src, story / clip)

    if args.assets:
        assets = Path(args.assets)
        assets.mkdir(parents=True, exist_ok=True)
        # photo | render, side by side with a thin gap
        v = compare[len(compare) // 2]
        photo, render = Image.open(web / v["photo"]), Image.open(web / v["render"])
        w, h = photo.size
        gap = 8
        sheet = Image.new("RGB", (2 * w + gap, h), (30, 35, 38))
        sheet.paste(photo, (0, 0))
        sheet.paste(render, (w + gap, 0))
        save_jpg(sheet, assets / "compare.jpg", 1600, 85)
        # training timelapse at README size
        tl = [Image.open(web / f["src"]).convert("RGB") for f in frames]
        tw = 720
        tl = [im.resize((tw, round(im.height * tw / im.width)), Image.Resampling.LANCZOS)
              for im in tl]
        durations = [70] * len(tl)
        durations[-1] = 1500
        tl[0].save(assets / "timelapse.webp", save_all=True, append_images=tl[1:],
                   duration=durations, loop=0, quality=80, method=6)
    print(f"story data: {len(frames)} timelapse frames, {len(compare)} comparison views, "
          f"{len(results)} scenes")


if __name__ == "__main__":
    main()
