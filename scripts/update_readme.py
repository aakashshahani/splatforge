"""Regenerate the results and performance tables in README.md from finished runs.

    python scripts/update_readme.py

Replaces the text between <!-- results:start --> / <!-- results:end --> and
<!-- perf:start --> / <!-- perf:end -->. Paper numbers come from export_site.PAPER.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from export_site import DATASET, PAPER, TITLES, run_metrics  # noqa: E402

ORDER = ["truck", "train", "playroom", "drjohnson"]


def results_table(outputs: Path, web: Path) -> str:
    rows = [
        "| Scene | PSNR ↑ | SSIM ↑ | LPIPS ↓ (paper's way) | Paper PSNR | Paper SSIM "
        "| Paper LPIPS | LPIPS, [-1, 1] inputs | Training | Splats | Download |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def bold(text, better):
        return f"**{text}**" if better else text

    for rid in ORDER:
        run = outputs / rid
        if not (run / "metrics.json").exists():
            continue
        m = run_metrics(run)
        log = json.loads((run / "log.json").read_text())
        man = json.loads((web / "scenes" / rid / "manifest.json").read_text())
        mb = man["stats"]["download_bytes"] / 2**20
        p = PAPER[rid]
        lp = m.get("lpips_paper")
        # bold only a clear LPIPS win; within 0.002 of the paper is a tie on one seed
        lp_text = "n/a" if lp is None else bold(f"{lp:.3f}", lp < p["lpips"] - 0.002)
        psnr_text = bold(f"{m['psnr']:.2f}", m["psnr"] > p["psnr"])
        ssim_text = bold(f"{m['ssim']:.3f}", m["ssim"] > p["ssim"])
        rows.append(
            f"| {TITLES[rid]} <sub>{DATASET[rid]}</sub> "
            f"| {psnr_text} | {ssim_text} | {lp_text} "
            f"| {p['psnr']:.2f} | {p['ssim']:.3f} | {p['lpips']:.3f} | {m['lpips']:.3f} "
            f"| {log[-1]['seconds'] / 60:.0f} min | {m['gaussians'] / 1e6:.2f}M | {mb:.1f} MB |"
        )
    return "\n".join(rows)


def perf_table(outputs: Path) -> str:
    bench = json.loads((outputs / "bench.json").read_text())
    base = bench["variants"][0]["ms"]
    rows = ["| Version | ms / step | Speedup |", "|---|---:|---:|"]
    for v in bench["variants"]:
        rows.append(f"| {v['label']} | {v['ms']:.0f} | {base / v['ms']:.1f}× |")
    return "\n".join(rows) + f"\n\n<sub>{bench['note']}</sub>"


def replace(text: str, name: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"README has no {name} markers")
    return pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main():
    root = Path(__file__).parent.parent
    readme = root / "README.md"
    text = readme.read_text()
    text = replace(text, "results", results_table(root / "outputs", root / "web" / "public"))
    text = replace(text, "perf", perf_table(root / "outputs"))
    readme.write_text(text)
    print("README tables updated")


if __name__ == "__main__":
    main()
