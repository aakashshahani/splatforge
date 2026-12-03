"""The CUDA rasterizer must agree with the PyTorch reference, forward and backward."""

import pytest
import torch

from splatforge import render_ref
from splatforge.gaussians import covariance_3d

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def random_scene(n, width, height, seed, opacity=(0.05, 0.95), depth=(1.0, 6.0), size=(0.02, 0.4)):
    from splatforge.scene import Camera

    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    cam = Camera(
        R=torch.eye(3), t=torch.zeros(3), fx=0.8 * width, fy=0.8 * width,
        cx=width / 2, cy=height / 2, width=width, height=height,
    ).to(dev)
    z = torch.rand(n, generator=g) * (depth[1] - depth[0]) + depth[0]
    xy = (torch.rand(n, 2, generator=g) * 2.6 - 1.3) * z[:, None] * 0.6
    means = torch.cat([xy, z[:, None]], 1).to(dev)
    scales = (torch.rand(n, 3, generator=g) * (size[1] - size[0]) + size[0]).to(dev)
    quats = torch.randn(n, 4, generator=g).to(dev)
    p = render_ref.project(means, covariance_3d(scales, quats), cam)
    colors = torch.rand(n, 3, generator=g).to(dev)
    opac = (torch.rand(n, generator=g) * (opacity[1] - opacity[0]) + opacity[0]).to(dev)
    bg = torch.rand(3, generator=g).to(dev)
    return p, colors, opac, bg


def run(fn, p, colors, opac, bg, width, height, seed=0):
    leaves = [
        p.means2d.detach().clone().requires_grad_(),
        p.conics.detach().clone().requires_grad_(),
        colors.clone().requires_grad_(),
        opac.clone().requires_grad_(),
        p.depths.detach().clone().requires_grad_(),
    ]
    m2d, con, col, op, dep = leaves
    rgb, acc, depth = fn(m2d, con, col, op, dep, p.radii, width, height, bg)
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_rgb = torch.randn(rgb.shape, generator=g, device="cuda")
    w_acc = torch.randn(acc.shape, generator=g, device="cuda")
    w_dep = torch.randn(depth.shape, generator=g, device="cuda")
    loss = (rgb * w_rgb).sum() + (acc * w_acc).sum() + 0.1 * (depth * w_dep).sum()
    grads = torch.autograd.grad(loss, leaves)
    return (rgb, acc, depth), grads


CASES = [
    # n, width, height, kwargs
    (1, 16, 16, {}),
    (50, 37, 29, {}),  # partial tiles on both edges
    (400, 64, 48, {}),
    (2000, 96, 80, {"opacity": (0.7, 0.99)}),  # deep stacks: early termination kicks in
    (300, 50, 40, {"size": (0.3, 1.5)}),  # huge splats spanning many tiles
    (1500, 128, 72, {"opacity": (0.01, 0.05)}),  # faint splats near the 1/255 cutoff
]


@pytest.mark.parametrize("n,width,height,kw", CASES)
def test_matches_reference(n, width, height, kw):
    from splatforge import cuda

    p, colors, opac, bg = random_scene(n, width, height, seed=n, **kw)
    (r1, a1, d1), g1 = run(render_ref.rasterize, p, colors, opac, bg, width, height)
    (r2, a2, d2), g2 = run(cuda.rasterize, p, colors, opac, bg, width, height)

    torch.testing.assert_close(r2, r1, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(a2, a1, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(d2, d1, atol=1e-4, rtol=1e-4)
    for name, x, y in zip(["means2d", "conics", "colors", "opacities", "depths"], g2, g1):
        scale = y.abs().max().clamp_min(1e-6)
        err = (x - y).abs().max() / scale
        assert err < 2e-3, f"{name}: max relative error {err:.2e}"


def test_empty_scene_is_background():
    from splatforge import cuda

    p, colors, opac, bg = random_scene(10, 32, 32, seed=0)
    radii = torch.zeros_like(p.radii)
    rgb, acc, depth = cuda.rasterize(p.means2d, p.conics, colors, opac, p.depths, radii, 32, 32, bg)
    torch.testing.assert_close(rgb, bg.expand(32, 32, 3))
    assert acc.abs().max() == 0 and depth.abs().max() == 0
