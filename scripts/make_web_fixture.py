"""Write the small scene the viewer's loader is tested on, with what Python reads from it.

    python scripts/make_web_fixture.py      # -> web/test/fixtures/
"""
import gzip
import json
import struct
from pathlib import Path

import numpy as np
import torch

from splatforge import webformat
from splatforge.gaussians import Gaussians

OUT = Path(__file__).resolve().parents[1] / "web" / "test" / "fixtures"


def main() -> None:
    torch.manual_seed(0)
    n = 300  # two chunks, the second one padded
    scene = Gaussians(
        means=torch.randn(n, 3) * 3,
        log_scales=torch.randn(n, 3) * 0.5 - 3,
        quats=torch.randn(n, 4),
        opacity_logits=torch.randn(n, 1) * 2,
        sh_dc=torch.randn(n, 1, 3),
        sh_rest=torch.randn(n, 15, 3) * 0.1,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "scene.sfg"
    webformat.export(scene, path, codebook_size=8, min_opacity=0)
    data = path.read_bytes()
    path.unlink()
    (OUT / "scene.sfg.gz").write_bytes(gzip.compress(data, mtime=0))

    version, splats, chunks, degree, k = struct.unpack_from("<5I", data, 4)
    rest = 3 * ((degree + 1) ** 2 - 1)
    codebook = np.frombuffer(data, "<f2", k * rest, 24).astype(np.float64)
    start = 24 + k * rest * 2
    start += -start % 4
    stride = 72 + webformat.CHUNK * 20
    ranges = np.stack([np.frombuffer(data, "<f4", 18, start + c * stride) for c in range(chunks)])
    words = np.stack([np.frombuffer(data, "<u4", webformat.CHUNK * 5, start + c * stride + 72)
                      for c in range(chunks)])
    (OUT / "scene.json").write_text(json.dumps({
        "version": version, "splats": splats, "chunks": chunks, "shDegree": degree, "restDim": rest,
        "codebook": codebook.tolist(), "ranges": ranges.astype(np.float64).ravel().tolist(),
        "words": words.ravel().tolist(),
    }) + "\n")


if __name__ == "__main__":
    main()
