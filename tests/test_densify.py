import torch

from splatforge.densify import PARAM_NAMES, Densifier, DensifyConfig
from splatforge.gaussians import Gaussians


def setup(n=10, scale=0.001):
    torch.manual_seed(0)
    pts = torch.randn(n, 3).numpy()
    cols = (torch.rand(n, 3) * 255).to(torch.uint8).numpy()
    g = Gaussians.from_points(pts, cols)
    with torch.no_grad():
        g.log_scales.fill_(torch.log(torch.tensor(scale)).item())
    opt = torch.optim.Adam([{"params": [getattr(g, k)], "lr": 1e-3} for k in PARAM_NAMES])
    # take one step so Adam has state for every parameter
    loss = sum(getattr(g, k).sum() for k in PARAM_NAMES)
    loss.backward()
    opt.step()
    return g, opt


def check_consistent(g, opt):
    n = len(g)
    for k in PARAM_NAMES:
        p = getattr(g, k)
        assert p.shape[0] == n, k
        assert any(p is q for grp in opt.param_groups for q in grp["params"]), k
        st = opt.state[p]
        assert st["exp_avg"].shape == p.shape and st["exp_avg_sq"].shape == p.shape, k


def test_clone_split_prune_keep_adam_in_sync():
    g, opt = setup(10)
    d = Densifier(g, opt, extent=1.0, cfg=DensifyConfig(grad_threshold=0.1))
    # pretend Gaussians 0-3 are hot; make 2 and 3 large so they split
    d.grad_accum[:4] = 1.0
    d.denom[:] = 1
    with torch.no_grad():
        g.log_scales[2:4] = 0.0
        g.opacity_logits[9] = -20.0  # transparent -> pruned
    info = d.densify_and_prune(prune_big=False)
    assert info == {"cloned": 2, "split": 2, "pruned": 1, "total": 10 + 2 + 2 - 1}
    check_consistent(g, opt)
    assert len(d.max_radii) == len(g)

    # split children are shrunk by 1.6x
    big = torch.exp(g.log_scales).max(1).values
    assert torch.isclose(big, torch.tensor(1 / 1.6)).sum() == 4

    # optimization keeps working on the new parameter objects
    loss = sum(getattr(g, k).sum() for k in PARAM_NAMES)
    loss.backward()
    opt.step()


def test_cap_limits_growth():
    g, opt = setup(10)
    d = Densifier(g, opt, extent=1.0, cfg=DensifyConfig(grad_threshold=0.1, max_gaussians=12))
    d.grad_accum[:] = torch.arange(10.0)
    d.denom[:] = 1
    d.densify_and_prune(prune_big=False)
    assert len(g) == 12
    check_consistent(g, opt)


def test_reset_opacity():
    g, opt = setup(5)
    d = Densifier(g, opt, extent=1.0)
    with torch.no_grad():
        g.opacity_logits.fill_(5.0)
    d.reset_opacity()
    assert torch.allclose(g.opacities, torch.full((5,), 0.01))
