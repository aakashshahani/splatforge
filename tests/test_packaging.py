"""Every third-party import in the package and the scripts is declared in pyproject.toml,
and the queue scripts behave when followed as the README says."""

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# import name -> distribution name, where they differ
DIST = {"PIL": "pillow"}


def declared() -> set[str]:
    text = (ROOT / "pyproject.toml").read_text()
    names = set()
    for block in re.findall(r"\[([^\]]*)\]", text):
        for spec in re.findall(r'"([A-Za-z0-9_.\-]+)[^"]*"', block):
            names.add(re.split(r"[<>=!~\[ ]", spec)[0].lower())
    return names


def imported() -> dict[str, str]:
    found = {}
    files = list((ROOT / "splatforge").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    local = {"splatforge"} | {p.stem for p in (ROOT / "scripts").glob("*.py")}
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            else:
                continue
            for m in mods:
                top = m.split(".")[0]
                if top in sys.stdlib_module_names or top in local or top == "__future__":
                    continue
                found[DIST.get(top, top).lower()] = path.name
    return found


def test_every_import_is_declared():
    missing = {d: f for d, f in imported().items() if d not in declared()}
    assert not missing, f"imported but not in pyproject.toml: {missing}"


def bash_available() -> bool:
    return shutil.which("bash") is not None and os.name == "posix"


def fake_repo(tmp_path: Path, python_body: str) -> Path:
    """A copy of the queue scripts next to a fake venv whose python is a shell stub."""
    (tmp_path / "scripts").mkdir()
    for name in ("reproduce.sh", "after_queue.sh"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts" / name)
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    stub = bin_dir / "python"
    stub.write_text("#!/usr/bin/env bash\n" + python_body)
    stub.chmod(0o755)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "activate").write_text(f'export PATH="{bin_dir}:$PATH"\n')
    return tmp_path


@pytest.mark.skipif(not bash_available(), reason="needs bash")
def test_reproduce_marks_done_only_when_every_step_succeeds(tmp_path):
    # training works, evaluation fails
    repo = fake_repo(tmp_path, 'case "$*" in *evaluate.py*) exit 1;; esac\nexit 0\n')
    (repo / "outputs" / "truck").mkdir(parents=True)  # what training leaves behind
    env = {**os.environ, "SCENES": "tandt/truck"}
    subprocess.run(["bash", "scripts/reproduce.sh"], cwd=repo, env=env, timeout=30, check=True,
                   capture_output=True)
    assert not (repo / "outputs" / "truck" / "DONE").exists()
    assert "evaluation FAILED" in (repo / "outputs" / "queue.log").read_text()

    # everything works
    (repo / "fakebin" / "python").write_text("#!/usr/bin/env bash\nexit 0\n")
    subprocess.run(["bash", "scripts/reproduce.sh"], cwd=repo, env=env, timeout=30, check=True,
                   capture_output=True)
    assert (repo / "outputs" / "truck" / "DONE").exists()


@pytest.mark.skipif(not bash_available(), reason="needs bash")
def test_after_queue_does_not_wait_when_nothing_is_running(tmp_path):
    repo = fake_repo(tmp_path, "exit 0\n")
    (repo / "outputs").mkdir()
    out = subprocess.run(["bash", "scripts/after_queue.sh"], cwd=repo, timeout=20, check=True,
                         capture_output=True, text=True)
    assert "semantic queue finished" in out.stdout
