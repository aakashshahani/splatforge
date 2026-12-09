import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from update_readme import results_table  # noqa: E402


def write_run(outputs, web, rid, summary, rescored=None):
    run = outputs / rid
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"summary": summary, "per_view": []}))
    if rescored:
        (run / "metrics_rescored.json").write_text(json.dumps({"summary": rescored}))
    (run / "log.json").write_text(json.dumps([{"seconds": 600, "gaussians": summary["gaussians"]}]))
    scene = web / "scenes" / rid
    scene.mkdir(parents=True)
    (scene / "manifest.json").write_text(
        json.dumps({"splats": 900_000, "stats": {"download_bytes": 2**20}}))


def test_table_shows_trained_splats_and_both_lpips(tmp_path):
    outputs, web = tmp_path / "outputs", tmp_path / "web"
    base = {"psnr": 25.0, "ssim": 0.85, "lpips": 0.176, "gaussians": 2_003_301}
    write_run(outputs, web, "truck", base, rescored={"lpips_paper": 0.1438})
    write_run(outputs, web, "train", {**base, "lpips_paper": 0.2405})
    table = results_table(outputs, web)
    truck = next(line for line in table.splitlines() if line.startswith("| Truck"))
    train = next(line for line in table.splitlines() if line.startswith("| Train"))
    # trained count, not the 0.90M left in the web file
    assert "2.00M" in truck and "0.90M" not in truck
    # paper-way LPIPS beats 0.148 clearly: bold; the [-1, 1] value is shown plainly
    assert "**0.144**" in truck and "| 0.148 |" in truck and "| 0.176 |" in truck
    # PSNR under the paper's 25.19 is not bold
    assert "| 25.00 |" in truck
    # 0.2405 vs 0.218 for Train is worse: not bold
    assert "| 0.240 |" in train
