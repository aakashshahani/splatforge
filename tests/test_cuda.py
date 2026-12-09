"""The CUDA rasterizer must agree with the PyTorch reference, forward and backward.

Tolerances are about ten times the largest error measured on these cases (GTX 1650,
three runs): rasterizer forward 9.5e-7 abs, gradients 1.4e-6 relative to the largest
gradient; fused path forward 1.5e-5 abs (means2d, in pixels), gradients 8.2e-6, SH
gradients per basis 3.2e-6.
"""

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

    torch.testing.assert_close(r2, r1, atol=5e-6, rtol=0)
    torch.testing.assert_close(a2, a1, atol=5e-6, rtol=0)
    torch.testing.assert_close(d2, d1, atol=1e-5, rtol=0)
    for name, x, y in zip(["means2d", "conics", "colors", "opacities", "depths"], g2, g1):
        scale = y.abs().max().clamp_min(1e-6)
        err = (x - y).abs().max() / scale
        assert err < 2e-5, f"{name}: max relative error {err:.2e}"


def test_empty_scene_is_background():
    from splatforge import cuda

    p, colors, opac, bg = random_scene(10, 32, 32, seed=0)
    radii = torch.zeros_like(p.radii)
    rgb, acc, depth = cuda.rasterize(p.means2d, p.conics, colors, opac, p.depths, radii, 32, 32, bg)
    torch.testing.assert_close(rgb, bg.expand(32, 32, 3))
    assert acc.abs().max() == 0 and depth.abs().max() == 0


def _rotated_camera(width, height, dev="cuda"):
    from splatforge.colmap import qvec_to_rotmat
    from splatforge.scene import Camera

    R = torch.tensor(qvec_to_rotmat([0.95, 0.1, -0.2, 0.15]), dtype=torch.float32)
    return Camera(
        R=R, t=torch.tensor([0.3, -0.2, 0.5]), fx=0.9 * width, fy=0.85 * width,
        cx=width / 2 + 1.3, cy=height / 2 - 0.7, width=width, height=height,
    ).to(dev)


def _random_gaussians(n, seed, dev="cuda"):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(n, 3, generator=g) * torch.tensor([2.0, 1.5, 1.0]) + torch.tensor(
        [0.0, 0.0, 3.0]
    )
    means[: n // 20, 2] = -2.0  # a few behind the camera
    return dict(
        means=means.to(dev),
        scales=(torch.rand(n, 3, generator=g) * 0.25 + 0.02).to(dev),
        quats=torch.randn(n, 4, generator=g).to(dev),
        opacities=(torch.rand(n, generator=g) * 0.9 + 0.05).to(dev),
        sh=(torch.randn(n, 16, 3, generator=g) * 0.4).to(dev),
    )


def _fused_vs_reference(degree):
    from splatforge import cuda

    width, height = 72, 56
    cam = _rotated_camera(width, height)
    params = _random_gaussians(800, seed=degree)
    bg = torch.tensor([0.1, 0.4, 0.7], device="cuda")

    results = []
    for render_params in (render_ref.render_params, cuda.render_params):
        leaves = {k: v.clone().requires_grad_() for k, v in params.items()}
        out = render_params(
            leaves["means"], leaves["scales"], leaves["quats"], leaves["opacities"],
            leaves["sh"], cam, bg, degree,
        )
        g = torch.Generator(device="cuda").manual_seed(7)
        loss = sum((out[k] * torch.randn(out[k].shape, generator=g, device="cuda")).sum()
                   for k in ("rgb", "alpha", "depth"))
        grads = torch.autograd.grad(loss, list(leaves.values()))
        results.append((out, dict(zip(leaves, grads))))

    return results


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_fused_render_matches_reference(degree):
    (o1, g1), (o2, g2) = _fused_vs_reference(degree)
    assert (o1["radii"] == o2["radii"]).all()
    assert (o1["radii"] > 0).sum() > 300
    vis = o1["radii"] > 0  # culled splats have no defined screen position
    torch.testing.assert_close(o2["means2d"][vis], o1["means2d"][vis], atol=2e-4, rtol=0)
    torch.testing.assert_close(o2["rgb"], o1["rgb"], atol=2e-5, rtol=0)
    torch.testing.assert_close(o2["alpha"], o1["alpha"], atol=2e-5, rtol=0)
    torch.testing.assert_close(o2["depth"], o1["depth"], atol=1e-4, rtol=0)
    for k in g1:
        scale = g1[k].abs().max().clamp_min(1e-6)
        err = ((g2[k] - g1[k]).abs().max() / scale).item()
        assert err < 1e-4, f"{k}: max relative error {err:.2e}"


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_sh_gradients_match_per_basis(degree):
    """Each SH basis on its own scale, so a wrong constant in a small high band shows up."""
    (_, g1), (_, g2) = _fused_vs_reference(degree)
    used = (degree + 1) ** 2
    for b in range(used):
        ref, got = g1["sh"][:, b], g2["sh"][:, b]
        assert ref.abs().max() > 0, f"basis {b} got no gradient"
        err = ((got - ref).abs().max() / ref.abs().max()).item()
        assert err < 5e-5, f"degree {degree}, basis {b}: max relative error {err:.2e}"
    # bands above the active degree do not affect the image
    if used < g2["sh"].shape[1]:
        assert g2["sh"][:, used:].abs().max() == 0


def test_lifting_a_constant_feature_map_returns_it():
    """Lifting averages features over each splat's pixels, so a constant map comes back."""
    from splatforge import cuda
    from splatforge.gaussians import Gaussians
    from splatforge.semantic import lift

    p = _random_gaussians(500, seed=11)
    g = Gaussians(p["means"], p["scales"].log(), p["quats"], torch.logit(p["opacities"])[:, None],
                  p["sh"][:, :1].contiguous(), p["sh"][:, 1:].contiguous())
    g.active_sh_degree = 3
    cam = _rotated_camera(64, 48)
    value = torch.tensor([0.3, -1.2, 2.0, 0.7, 5.0], device="cuda")
    fmap = value.expand(12, 16, 5).contiguous()
    with torch.no_grad():
        feat, weight = lift(g, [cam, cam], [fmap, fmap], cuda._load())
    seen = weight > 1e-3
    assert seen.sum() > 100
    torch.testing.assert_close(feat[seen], value.expand(int(seen.sum()), 5), atol=1e-4, rtol=1e-4)
    # splats that never touch a pixel get no weight
    assert (weight[~seen] < 1e-3).all()
