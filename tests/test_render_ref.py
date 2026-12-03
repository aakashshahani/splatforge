import torch

from splatforge.gaussians import Gaussians, covariance_3d
from splatforge.render_ref import project, rasterize, rasterize_bruteforce, render, render_params
from splatforge.scene import Camera

D = torch.float64


def make_camera(width=40, height=30, dtype=D):
    return Camera(
        R=torch.eye(3, dtype=dtype), t=torch.zeros(3, dtype=dtype),
        fx=50.0, fy=50.0, cx=width / 2, cy=height / 2, width=width, height=height,
    )


def make_gaussians(n, seed=0, dtype=D, opacity=0.6, sh_scale=0.5):
    g = torch.Generator().manual_seed(seed)
    means = torch.cat(
        [torch.rand(n, 2, generator=g, dtype=dtype) * 2.4 - 1.2,
         torch.rand(n, 1, generator=g, dtype=dtype) * 3 + 2],
        dim=1,
    )
    gs = Gaussians(
        means=means,
        log_scales=torch.log(torch.rand(n, 3, generator=g, dtype=dtype) * 0.15 + 0.05),
        quats=torch.randn(n, 4, generator=g, dtype=dtype),
        opacity_logits=torch.logit(torch.full((n, 1), opacity, dtype=dtype)),
        sh_dc=torch.randn(n, 1, 3, generator=g, dtype=dtype) * sh_scale,
        sh_rest=torch.randn(n, 15, 3, generator=g, dtype=dtype) * 0.1,
    )
    gs.active_sh_degree = 3
    return gs


def test_single_gaussian_peak_color():
    cam = make_camera(33, 33)
    gs = make_gaussians(1)
    with torch.no_grad():
        gs.means.copy_(torch.tensor([[0.0, 0.0, 3.0]], dtype=D))
        gs.log_scales.fill_(torch.log(torch.tensor(0.2)).item())
        gs.sh_rest.zero_()
    bg = torch.tensor([0.1, 0.2, 0.3], dtype=D)
    out = render(gs, cam, bg=bg)

    color = (gs.sh_dc[0, 0] * 0.28209479177387814 + 0.5).clamp_min(0)
    # pixel (16, 16) is centered at 16.5, the splat sits on cx = 16.5
    expected = 0.6 * color + 0.4 * bg
    torch.testing.assert_close(out["rgb"][16, 16], expected.detach())
    torch.testing.assert_close(out["alpha"][16, 16], torch.tensor(0.6, dtype=D))
    torch.testing.assert_close(out["depth"][16, 16], torch.tensor(0.6 * 3.0, dtype=D))
    # far corner untouched
    torch.testing.assert_close(out["rgb"][0, 0], bg)


def test_projection_matches_pinhole():
    cam = Camera(
        R=torch.eye(3, dtype=D), t=torch.tensor([0.1, -0.2, 0.5], dtype=D),
        fx=80.0, fy=60.0, cx=31.0, cy=17.0, width=64, height=40,
    )
    means = torch.tensor([[0.3, 0.1, 2.0], [-0.5, 0.4, 4.0]], dtype=D)
    identity = torch.tensor([[1.0, 0, 0, 0]] * 2, dtype=D)
    cov = covariance_3d(torch.full((2, 3), 0.05, dtype=D), identity)
    p = project(means, cov, cam)
    cam_pts = means + cam.t
    u = 80 * cam_pts[:, 0] / cam_pts[:, 2] + 31
    v = 60 * cam_pts[:, 1] / cam_pts[:, 2] + 17
    torch.testing.assert_close(p.means2d, torch.stack([u, v], -1))
    torch.testing.assert_close(p.depths, cam_pts[:, 2])


def test_culls_behind_camera():
    cam = make_camera()
    cov = torch.eye(3, dtype=D).expand(2, 3, 3) * 0.01
    p = project(torch.tensor([[0, 0, -3.0], [0, 0, 0.1]], dtype=D), cov, cam)
    assert (p.radii == 0).all()
    assert torch.isfinite(p.means2d).all() and torch.isfinite(p.conics).all()


def test_front_splat_occludes_back_one():
    cam = make_camera(17, 17)
    gs = make_gaussians(2, opacity=0.99)
    with torch.no_grad():
        gs.means.copy_(torch.tensor([[0.0, 0.0, 5.0], [0.0, 0.0, 2.0]], dtype=D))
        gs.log_scales.fill_(-1.0)
        gs.sh_dc.copy_(torch.tensor([[[2.0, -2.0, -2.0]], [[-2.0, 2.0, -2.0]]], dtype=D))
        gs.sh_rest.zero_()
    rgb = render(gs, cam)["rgb"][8, 8]
    assert rgb[1] > 0.9 and rgb[0] < 0.05  # green, the nearer one, wins


def _inputs(n=60, seed=1, width=45, height=37):
    cam = make_camera(width, height)
    gs = make_gaussians(n, seed=seed)
    cov = covariance_3d(gs.scales, gs.quats)
    p = project(gs.means, cov, cam)
    colors = torch.rand(n, 3, dtype=D, generator=torch.Generator().manual_seed(seed))
    bg = torch.tensor([0.2, 0.5, 0.9], dtype=D)
    return p, colors, gs.opacities.detach(), width, height, bg


def test_tiled_matches_bruteforce_forward_and_backward():
    p, colors, opac, w, h, bg = _inputs()
    assert (p.radii > 0).sum() > 30

    leaves = [p.means2d.detach().requires_grad_(), p.conics.detach().requires_grad_(),
              colors.requires_grad_(), opac.requires_grad_()]
    outs = []
    for fn in (rasterize, rasterize_bruteforce):
        rgb, acc, dep = fn(*leaves, p.depths.detach(), p.radii, w, h, bg)
        loss = (rgb * torch.linspace(0, 1, 3, dtype=D)).sum() + acc.sum() + 0.1 * dep.sum()
        grads = torch.autograd.grad(loss, leaves)
        outs.append((rgb, acc, dep, grads))
    (r1, a1, d1, g1), (r2, a2, d2, g2) = outs
    torch.testing.assert_close(r1, r2)
    torch.testing.assert_close(a1, a2)
    torch.testing.assert_close(d1, d2)
    for x, y in zip(g1, g2):
        torch.testing.assert_close(x, y)


def test_gradients_match_finite_differences():
    """End-to-end gradcheck: Gaussian parameters -> rendered image."""
    cam = make_camera(14, 11)
    gs = make_gaussians(4, seed=3, opacity=0.5)
    bg = torch.tensor([0.3, 0.3, 0.3], dtype=D)

    def f(means, log_scales, quats, opacity_logits, sh):
        out = render_params(
            means, log_scales.exp(), quats, torch.sigmoid(opacity_logits).squeeze(-1), sh, cam, bg
        )
        return out["rgb"], out["alpha"], out["depth"]

    xs = [
        gs.means.detach().clone(),
        torch.full_like(gs.log_scales, -1.2),
        gs.quats.detach().clone(),
        gs.opacity_logits.detach().clone(),
        gs.sh.detach().clone(),
    ]
    xs = [x.requires_grad_() for x in xs]
    assert torch.autograd.gradcheck(f, xs, eps=1e-6, atol=1e-5, rtol=1e-4)
