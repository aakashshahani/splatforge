"""The splat cap is the same in train.py, DensifyConfig and reproduce.sh."""

import re
from pathlib import Path

from splatforge.densify import DensifyConfig

ROOT = Path(__file__).resolve().parents[1]


def test_splat_cap_defaults_agree():
    train = (ROOT / "scripts" / "train.py").read_text()
    m = re.search(r'"--max-gaussians", type=int, default=([\d_]+)', train)
    assert m, "train.py --max-gaussians default not found"
    train_cap = int(m.group(1).replace("_", ""))

    repro = (ROOT / "scripts" / "reproduce.sh").read_text()
    m = re.search(r"^DEFAULT_CAP=(\d+)$", repro, re.M)
    assert m, "reproduce.sh DEFAULT_CAP not found"
    assert '"${MAX_GAUSSIANS:-${CAP[$id]:-$DEFAULT_CAP}}"' in repro

    assert train_cap == DensifyConfig().max_gaussians == int(m.group(1))
