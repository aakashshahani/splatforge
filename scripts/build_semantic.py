"""Make a trained scene searchable by text.

    python scripts/build_semantic.py outputs/truck --id truck

Needs the scene's web export first (scripts/export_web.py writes web_order.npy).
Writes outputs/<id>/semantic.pt and web/public/scenes/<id>/{semantic.bin.gz,
semantic.json}: a codebook of unit CLIP embeddings, one u16 code per file slot, the
canonical negatives for relevancy, and precomputed embeddings for suggested queries.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from splatforge import cuda, semantic
from splatforge.gaussians import Gaussians
from splatforge.scene import load_scene
from splatforge.webformat import kmeans

# candidate suggestions; only the ones that pick out something specific are kept
VOCAB = [
    "truck", "wheel", "tire", "headlight", "license plate", "wooden planks", "umbrella",
    "tree", "leaves", "street lamp", "flowers", "building", "window", "glass door",
    "sidewalk", "manhole cover", "chair", "table", "sign", "car", "train", "rails",
    "gravel", "sky", "mountain", "fence", "painting", "picture frame", "sofa", "rug",
    "toys", "bookshelf", "books", "lamp", "fireplace", "door", "ceiling", "floor",
    "curtains", "piano", "plant", "staircase", "mirror", "cushion",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--id", required=True)
    ap.add_argument("--web", default="web/public/scenes")
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--codebook", type=int, default=4096)
    ap.add_argument("--max-views", type=int, default=0)
    ap.add_argument("--pca-views", type=int, default=10)
    ap.add_argument("--no-masks", dest="masks", action="store_false",
                    help="skip Segment Anything masks (blurrier, about 2x faster)")
    ap.add_argument("--down", type=int, default=4, help="feature map cell size in pixels")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    scene = load_scene(cfg["scene"], downscale=cfg["downscale"])
    cams, imgs = scene.train_cameras, scene.train_images
    if args.max_views:
        step = max(1, len(cams) // args.max_views)
        cams, imgs = cams[::step][: args.max_views], imgs[::step][: args.max_views]

    t0 = time.time()
    # phase 1: object masks for every photo, with SAM alone on the GPU (kept small, on
    # CPU, and cached on disk so a rerun skips this phase)
    small_masks = {}
    cache = run / f"sam_masks_{len(imgs)}.pt"
    if args.masks and cache.exists():
        small_masks = torch.load(cache, weights_only=True)
        print(f"  masks: loaded {len(small_masks)} from cache", flush=True)
    elif args.masks:
        segmenter = semantic.Segmenter()
        for i, img in enumerate(imgs):
            small_masks[i] = segmenter.masks(img, full_res=False).cpu()
            if i % 40 == 0:
                print(f"  masks {i + 1}/{len(imgs)} ({time.time() - t0:.0f}s)", flush=True)
        segmenter = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.save(small_masks, cache)
    # with masks for detail, the crop pyramid only needs to supply context
    scales = (0.3, 0.5) if args.masks else (0.15, 0.3, 0.5)

    # phase 2: CLIP features, with CLIP alone on the GPU
    clip = semantic.Clip()

    def features_of(i):
        img = imgs[i]
        f = semantic.dense_features(img, clip, scales=scales, down=args.down)
        if args.masks:
            m = semantic.upsample_masks(small_masks[i].to(clip.device), *img.shape[:2])
            masked, covered = semantic.mask_features(img, m, clip, down=args.down)
            f = semantic.combine(f, masked, covered)
        return f

    # PCA basis from a spread-out subset of views; their full features are kept so
    # every photo is only processed once
    pick = np.linspace(0, len(imgs) - 1, min(args.pca_views, len(imgs))).round().astype(int)
    full = {int(i): features_of(int(i)) for i in pick}
    sample = torch.cat([f.reshape(-1, 512)[torch.randperm(f.shape[0] * f.shape[1])[:4000]]
                        for f in full.values()])
    mean, basis = semantic.fit_pca(sample, args.pca)
    var = sample.sub(mean).matmul(basis.T).var(0).sum()
    print(f"pca: {args.pca} dims keep {100 * var / sample.var(0).sum():.1f}% of feature variance",
          flush=True)

    maps = []
    for i in range(len(imgs)):
        f = full.pop(i) if i in full else features_of(i)
        maps.append(((f - mean) @ basis.T).half().cpu())
        if i % 20 == 0:
            print(f"  features {i + 1}/{len(imgs)} ({time.time() - t0:.0f}s)", flush=True)
    text_neg = clip.texts(semantic.CANONICAL_NEGATIVES)
    text_vocab = clip.texts(VOCAB)
    clip = None  # free GPU memory before lifting
    small_masks.clear()
    gc.collect()
    torch.cuda.empty_cache()

    g = Gaussians.load_ply(run / "point_cloud.ply").cuda()
    feat, weight = semantic.lift(g, list(cams), maps, cuda._load())  # maps move to GPU one by one
    seen = weight > 0.05
    print(f"lifted onto {int(seen.sum()):,} of {len(g):,} splats ({time.time() - t0:.0f}s)")

    # codebook in PCA space (distances there equal distances in the subspace)
    centers, assign = kmeans(feat[seen].float(), args.codebook)
    code512 = F.normalize(mean + centers @ basis, dim=-1)
    null = len(code512)  # unseen splats point at an all-zero code, which never matches
    codes = torch.full((len(g),), null, dtype=torch.long, device=feat.device)
    codes[seen] = assign
    codebook = torch.cat([code512, torch.zeros(1, 512, device=code512.device)])
    torch.save({"codebook": codebook.cpu(), "codes": codes.cpu(), "weight": weight.cpu()},
               run / "semantic.pt")

    # keep suggestions that light up a specific part of the scene
    counts = torch.bincount(assign, minlength=len(code512)).float()
    chips = []
    for word, q in zip(VOCAB, text_vocab):
        r = semantic.relevancy(code512, q, text_neg)
        frac = float(counts[r > 0.55].sum() / counts.sum())
        if 0.003 < frac < 0.25 and float(r.max()) > 0.6:
            chips.append((float(r.max()), word, q, frac))
    chips.sort(reverse=True)
    chips = chips[:8]
    print("suggestions:", [(w, round(f, 3)) for _, w, _, f in chips])

    # web files, slot-aligned with scene.sfg.gz
    out = Path(args.web) / args.id
    order = np.load(run / "web_order.npy")
    slot_codes = np.where(order >= 0, codes.cpu().numpy()[np.maximum(order, 0)], null)
    blob = b"SFS1" + struct.pack("<4I", 1, len(slot_codes), len(codebook), 512)
    blob += codebook.half().cpu().numpy().astype("<f2").tobytes()
    blob += slot_codes.astype("<u2").tobytes()
    with gzip.open(out / "semantic.bin.gz", "wb", compresslevel=9) as f:
        f.write(blob)

    def vec(t):
        return [round(float(v), 5) for v in t]

    meta = {
        "model": semantic.MODEL_ID,
        "temperature": 0.1,
        "threshold": 0.55,
        "negatives": [vec(t) for t in text_neg],
        "suggestions": [{"label": w, "embedding": vec(q)} for _, w, q, _ in chips],
    }
    (out / "semantic.json").write_text(json.dumps(meta))
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["searchable"] = True
    manifest_path.write_text(json.dumps(manifest))
    mb = (out / "semantic.bin.gz").stat().st_size / 2**20
    print(f"{args.id}: semantic.bin.gz {mb:.1f} MB, {len(chips)} suggestions, "
          f"{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
