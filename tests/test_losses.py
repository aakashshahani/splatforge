import math

import numpy as np
import torch
from scipy.ndimage import correlate

from splatforge.losses import psnr, ssim


def test_psnr_known_value():
    gt = torch.rand(20, 30, 3)
    assert math.isclose(psnr(gt + 0.1, gt).item(), 20.0, abs_tol=1e-3)  # MSE 0.01
    assert math.isclose(psnr(gt + 0.01, gt).item(), 40.0, abs_tol=1e-2)


def test_ssim_of_identical_images_is_one():
    x = torch.rand(40, 50, 3)
    assert math.isclose(ssim(x, x).item(), 1.0, abs_tol=1e-6)
    assert ssim(x, (x + 0.2 * torch.randn_like(x)).clamp(0, 1)).item() < 0.9


def test_ssim_with_a_one_pixel_window_is_the_closed_form():
    # with no blur the variances vanish and SSIM is (2xy + c1) / (x^2 + y^2 + c1) per pixel
    torch.manual_seed(0)
    x, y = torch.rand(8, 9, 3, dtype=torch.float64), torch.rand(8, 9, 3, dtype=torch.float64)
    c1 = 0.01**2
    expected = ((2 * x * y + c1) / (x * x + y * y + c1)).mean()
    torch.testing.assert_close(ssim(x, y, window=1), expected)


def test_ssim_matches_an_independent_numpy_version():
    # Gaussian window 11, sigma 1.5, zero padding: the same setup as the 3DGS authors' code
    rng = np.random.default_rng(1)
    x = rng.random((32, 40, 3))
    y = np.clip(x + 0.1 * rng.normal(size=x.shape), 0, 1)
    t = np.arange(11) - 5
    g = np.exp(-t * t / (2 * 1.5**2))
    g /= g.sum()
    w = np.outer(g, g)

    def blur(a):
        return np.stack([correlate(a[..., c], w, mode="constant") for c in range(3)], -1)

    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    got = ssim(torch.from_numpy(x), torch.from_numpy(y)).item()
    assert math.isclose(got, s.mean(), abs_tol=1e-9)
