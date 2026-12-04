"""Turn a folder of frames into an animated WebP.

    python scripts/make_timelapse.py outputs/truck/timelapse assets/truck_timelapse.webp
    python scripts/make_timelapse.py flythrough_frames assets/truck.webp --all --fps 30

For training timelapses, frames are picked on a log scale of training steps, since
nearly all of the visible change happens early, and the last frame is held for a moment.
With --all every frame is used in order (for viewer fly-throughs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--count", type=int, default=90)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--hold", type=float, default=1.5, help="seconds to hold the final frame")
    ap.add_argument("--all", action="store_true", help="use every frame, in order")
    ap.add_argument("--quality", type=int, default=82)
    args = ap.parse_args()

    files = sorted([*Path(args.frames).glob("*.jpg"), *Path(args.frames).glob("*.png")])
    if args.all:
        picks = list(range(len(files)))
    else:
        steps = np.array([int(f.stem) for f in files])
        targets = np.geomspace(max(steps.min(), 1), steps.max(), args.count)
        picks = sorted({int(np.abs(steps - t).argmin()) for t in targets})

    frames = []
    for i in picks:
        im = Image.open(files[i]).convert("RGB")
        h = round(im.height * args.width / im.width)
        frames.append(im.resize((args.width, h), Image.Resampling.LANCZOS))
    durations = [1000 // args.fps] * len(frames)
    if not args.all:
        durations[-1] = int(args.hold * 1000)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   quality=args.quality, method=6)
    print(f"{len(frames)} frames -> {args.out} ({Path(args.out).stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
