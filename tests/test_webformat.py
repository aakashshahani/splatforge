import numpy as np
import pytest
import torch

from splatforge import webformat
from splatforge.gaussians import Gaussians


def test_rotation_packing_round_trip():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(5000, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    back = webformat.unpack_rotations(webformat.pack_rotations(q))
    # q and -q are the same rotation
    dot = np.abs((q * back).sum(1))
    assert dot.min() > 0.9995


def test_morton_order_is_a_permutation():
    xyz = np.random.default_rng(1).normal(size=(1000, 3))
    order = webformat.morton_order(xyz)
    assert sorted(order.tolist()) == list(range(1000))


def test_export_round_trip(tmp_path):
    torch.manual_seed(0)
    n = 1000  # not a multiple of the chunk size, so the last chunk gets padded
    g = Gaussians(
        means=torch.randn(n, 3) * 3,
        log_scales=torch.randn(n, 3) * 0.5 - 3,
        quats=torch.randn(n, 4),
        opacity_logits=torch.randn(n, 1) * 2,
        sh_dc=torch.randn(n, 1, 3),
        sh_rest=torch.randn(n, 15, 3) * 0.1,
    )
    info = webformat.export(g, tmp_path / "s.sfg", codebook_size=64, min_opacity=0)
    assert info["splats"] == n and info["chunks"] == 4
    assert (tmp_path / "s.sfg").stat().st_size == info["bytes"]

    d = webformat.load(tmp_path / "s.sfg")
    assert d["count"] == n and d["sh_degree"] == 3
    # padding splats are invisible
    assert (d["opacities"][n:] == 0).all()

    # file_order says which original splat sits in each slot
    order = info["file_order"]
    assert len(order) == 4 * 256 and (order[order >= 0] < n).all()
    assert sorted(order[order >= 0].tolist()) == list(range(n))
    real = order >= 0
    np.testing.assert_allclose(d["means"][real], g.means.detach().numpy()[order[real]], atol=1e-3)

    # match decoded splats back to the originals by position
    means = g.means.detach().numpy()
    dec = d["means"][:n]
    idx = np.argmin(((dec[:, None, :] - means[None]) ** 2).sum(-1), axis=1)
    assert len(set(idx.tolist())) == n
    np.testing.assert_allclose(dec, means[idx], atol=1e-3)
    np.testing.assert_allclose(d["log_scales"][:n], g.log_scales.detach().numpy()[idx], atol=0.02)
    opac = g.opacities.detach().numpy()[idx]
    np.testing.assert_allclose(d["opacities"][:n], opac, atol=0.5 / 255)
    rgb = g.sh_dc.detach().numpy()[idx, 0] * 0.28209479177387814 + 0.5
    np.testing.assert_allclose(d["rgb"][:n], rgb, atol=0.02)


def test_export_rejects_bad_codebook_and_empty_scene(tmp_path):
    import pytest

    n = 50
    g = Gaussians(
        means=torch.randn(n, 3),
        log_scales=torch.full((n, 3), -3.0),
        quats=torch.randn(n, 4),
        opacity_logits=torch.full((n, 1), -10.0),  # opacity ~4.5e-5, under 1/255
        sh_dc=torch.randn(n, 1, 3),
        sh_rest=torch.randn(n, 15, 3) * 0.1,
    )
    with pytest.raises(ValueError, match="codebook_size"):
        webformat.export(g, tmp_path / "a.sfg", codebook_size=70000, min_opacity=0)
    with pytest.raises(ValueError, match="no splats left"):
        webformat.export(g, tmp_path / "b.sfg", codebook_size=16)


def test_a_file_from_another_format_version_is_refused(tmp_path):
    path = tmp_path / "s.sfg"
    path.write_bytes(b"SFG1" + (2).to_bytes(4, "little") + bytes(16))
    with pytest.raises(ValueError, match="version 2"):
        webformat.load(path)
    path.write_bytes(b"PLY!" + bytes(20))
    with pytest.raises(ValueError, match="not an .sfg"):
        webformat.load(path)
