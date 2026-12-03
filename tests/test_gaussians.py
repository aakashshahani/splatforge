import numpy as np
import torch

from splatforge.gaussians import Gaussians, covariance_3d, quat_to_rotmat


def test_init_from_points_sizes_by_neighbours():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [10, 10, 10]], dtype=np.float32)
    g = Gaussians.from_points(pts, np.full((5, 3), 128, dtype=np.uint8))
    s = g.scales.detach()
    assert torch.allclose(s[:, 0], s[:, 1]) and torch.allclose(s[:, 1], s[:, 2])
    assert s[4, 0] > 5 * s[0, 0]  # the outlier gets a much bigger splat
    assert torch.allclose(g.opacities, torch.full((5,), 0.1))


def test_covariance_is_symmetric_positive_definite():
    torch.manual_seed(0)
    scales = torch.rand(100, 3) + 0.01
    quats = torch.randn(100, 4)
    cov = covariance_3d(scales, quats)
    torch.testing.assert_close(cov, cov.transpose(1, 2))
    assert (torch.linalg.eigvalsh(cov) > 0).all()
    # eigenvalues are the squared scales
    torch.testing.assert_close(
        torch.linalg.eigvalsh(cov).sort(1).values, (scales**2).sort(1).values, atol=1e-5, rtol=1e-4
    )
    R = quat_to_rotmat(quats)
    eye = torch.eye(3).expand(100, 3, 3)
    torch.testing.assert_close(R @ R.transpose(1, 2), eye, atol=1e-5, rtol=0)


def test_ply_round_trip(tmp_path):
    torch.manual_seed(0)
    n = 7
    g = Gaussians(
        means=torch.randn(n, 3), log_scales=torch.randn(n, 3), quats=torch.randn(n, 4),
        opacity_logits=torch.randn(n, 1), sh_dc=torch.randn(n, 1, 3), sh_rest=torch.randn(n, 15, 3),
    )
    g.save_ply(tmp_path / "s.ply")
    h = Gaussians.load_ply(tmp_path / "s.ply")
    for name in ["means", "log_scales", "quats", "opacity_logits", "sh_dc", "sh_rest"]:
        torch.testing.assert_close(getattr(h, name), getattr(g, name))
    assert h.max_sh_degree == 3
