import math

import torch

from splatforge import sh


def fibonacci_sphere(n: int) -> torch.Tensor:
    i = torch.arange(n, dtype=torch.float64) + 0.5
    phi = torch.acos(1 - 2 * i / n)
    theta = math.pi * (1 + 5**0.5) * i
    return torch.stack(
        [torch.cos(theta) * torch.sin(phi), torch.sin(theta) * torch.sin(phi), torch.cos(phi)], -1
    )


def test_basis_is_orthonormal_on_the_sphere():
    dirs = fibonacci_sphere(200_000)
    Y = sh.sh_basis(dirs, 3)
    gram = 4 * math.pi * (Y.T @ Y) / len(dirs)
    torch.testing.assert_close(gram, torch.eye(16, dtype=torch.float64), atol=2e-3, rtol=0)


def test_degree_zero_is_view_independent():
    coeffs = torch.randn(5, 16, 3)
    a = sh.eval_sh(coeffs, torch.nn.functional.normalize(torch.randn(5, 3), dim=-1), 0)
    b = sh.eval_sh(coeffs, torch.nn.functional.normalize(torch.randn(5, 3), dim=-1), 0)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, coeffs[:, 0] * sh.C0)


def test_rgb_round_trip():
    rgb = torch.rand(10, 3)
    torch.testing.assert_close(sh.sh_to_rgb(sh.rgb_to_sh(rgb)), rgb)


def test_higher_degrees_ignore_unused_coefficients():
    dirs = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
    coeffs = torch.randn(8, 16, 3)
    junk = coeffs.clone()
    junk[:, 4:] = 1e6
    torch.testing.assert_close(sh.eval_sh(coeffs, dirs, 1), sh.eval_sh(junk, dirs, 1))
