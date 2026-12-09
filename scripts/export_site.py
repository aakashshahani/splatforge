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
# Table 7 (SSIM), Table 8 (PSNR) and Table 9 (LPIPS).
PAPER = {
    "truck": {"psnr": 25.187, "ssim": 0.879, "lpips": 0.148},
    "train": {"psnr": 21.097, "ssim": 0.802, "lpips": 0.218},
    "drjohnson": {"psnr": 28.766, "ssim": 0.899, "lpips": 0.244},
    "playroom": {"psnr": 30.044, "ssim": 0.906, "lpips": 0.241},
}
DATASET = {"truck": "Tanks and Temples", "train": "Tanks and Temples",
           "drjohnson": "Deep Blending", "playroom": "Deep Blending"}
TITLES = {"truck": "Truck", "train": "Train", "drjohnson": "Dr Johnson", "playroom": "Playroom"}


def run_metrics(run: Path) -> dict:
    """The summary from metrics.json. Runs scored before evaluate.py had lpips_paper get it
    from metrics_rescored.json (evaluate.py --out), which leaves the original file alone."""
    m = json.loads((run / "metrics.json").read_text())["summary"]
    rescored = run / "metrics_rescored.json"
    if "lpips_paper" not in m and rescored.exists():
        m["lpips_paper"] = json.loads(rescored.read_text())["summary"]["lpips_paper"]
    return m


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def results_section(outputs: Path, web: Path, runs: list[str], gpu: str) -> tuple[list, str]:
    """Rows for the results table and the note under it."""
    results, caps, reached = [], {}, []
    for rid in runs:
        run = outputs / rid
        metrics = run_metrics(run)
        log = json.loads((run / "log.json").read_text())
        manifest = json.loads((web / "scenes" / rid / "manifest.json").read_text())
        results.append({
            "scene": TITLES.get(rid, rid), "dataset": DATASET.get(rid, ""),
            "psnr": metrics["psnr"], "ssim": metrics["ssim"],
            "lpips": metrics["lpips"], "lpips_paper": metrics.get("lpips_paper"),
            "paper_psnr": PAPER[rid]["psnr"], "paper_ssim": PAPER[rid]["ssim"],
            "paper_lpips": PAPER[rid]["lpips"],
            "minutes": log[-1]["seconds"] / 60,
            "splats": metrics["gaussians"],  # as trained; the web file drops near-invisible ones
            "web_splats": manifest["splats"],
            "mb": manifest["stats"]["download_bytes"] / 2**20,
        })
        caps[rid] = json.loads((run / "config.json").read_text()).get("max_gaussians", 0)
        if max(e["gaussians"] for e in log) >= 0.99 * caps[rid]:
            reached.append(TITLES.get(rid, rid))

    common = max(set(caps.values()), key=list(caps.values()).count)
    cap_text = f"with a cap of {common / 1e6:.1f} million splats"
    others = [f"{caps[r] / 1e6:.1f} million for {TITLES.get(r, r)}" for r in runs
              if caps[r] != common]
    if others:
        cap_text += f" ({_and(others)})"
    cap_text += (f", which {_and(reached)} reached" if reached
                 else ", which none of these scenes reached")
    note = (
        f"splatforge numbers: one training run per scene (seed 0), 30,000 steps on an {gpu} "
        f"with 4 GB of memory, at the resolution the dataset ships with, {cap_text}. Splats is "
        "the trained count; the web file drops the ones under 1/255 opacity. LPIPS is computed "
        "the way the authors' code does it: renders rounded to 8 bits, images in [0, 1]. The "
        "lpips package documents [-1, 1] inputs, which gives higher numbers for the same "
        "renders ("
        + ", ".join(f"{r['lpips']:.3f}" for r in results)
        + "). Paper numbers: the authors' per-scene results (Tables 7, 8 and 9 of "
        "arXiv:2308.04079), trained on an NVIDIA A6000."
    )
    return results, note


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

    manifests, gallery = {}, []
    for rid in args.runs:
        run = outputs / rid
        metrics = run_metrics(run)
        manifest = json.loads((web / "scenes" / rid / "manifest.json").read_text())
        manifests[rid] = manifest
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
    results, results_note = results_section(outputs, web, args.runs, gpu)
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
        "results_note": results_note,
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
