"""Adaptive density control: grow Gaussians where the scene is under-reconstructed,
remove ones that contribute nothing.

Follows the strategy from the 3DGS paper:
  * Gaussians whose screen-space position gradient stays large are under-fitting;
    small ones get cloned, large ones get split into two smaller ones.
  * Nearly transparent Gaussians, and ones that grow huge, are pruned.
  * Opacities are periodically reset to a low value so floaters can die off.

Every change to the parameter set is mirrored in the Adam state so optimization
continues smoothly instead of restarting from zero moments.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .gaussians import Gaussians, inverse_sigmoid, quat_to_rotmat

PARAM_NAMES = ["means", "sh_dc", "sh_rest", "opacity_logits", "log_scales", "quats"]


@dataclass
class DensifyConfig:
    start: int = 500
    stop: int = 15_000
    every: int = 100
    reset_opacity_every: int = 3000
    grad_threshold: float = 0.0002  # in NDC units, as in the paper
    percent_dense: float = 0.01  # clone vs split boundary, fraction of scene extent
    min_opacity: float = 0.005
    max_screen_radius: float = 20.0  # pixels; only enforced after the first opacity reset
    # The reference 3DGS code resets its screen-radius tracker during densification,
    # right before pruning reads it, so this rule never actually fires there. Pruning
    # big-on-screen splats for real deletes large, legitimate ones (ground near the
    # camera, sky). Measured on Truck at step 7k: 21.57 dB with it, 23.85 dB without.
    prune_screen: bool = False
    max_world_scale: float = 0.1  # fraction of scene extent
    max_gaussians: int = 3_000_000  # hard cap so a 4 GB GPU never runs out of memory


class Densifier:
    def __init__(self, gaussians: Gaussians, optimizer: torch.optim.Adam, extent: float,
                 cfg: DensifyConfig | None = None):
        self.g = gaussians
        self.opt = optimizer
        self.extent = extent
        self.cfg = cfg or DensifyConfig()
        self._reset_stats()

    def _reset_stats(self):
        n, dev = len(self.g), self.g.means.device
        self.grad_accum = torch.zeros(n, device=dev)
        self.denom = torch.zeros(n, device=dev)
        self.max_radii = torch.zeros(n, device=dev)

    @torch.no_grad()
    def observe(self, means2d: torch.Tensor, radii: torch.Tensor, width: int, height: int):
        """Record view-space gradient stats after loss.backward(); means2d must retain grad."""
        visible = radii > 0
        grad = means2d.grad
        if grad is None:
            return
        # pixel-space gradient -> NDC-space gradient, so the paper's threshold applies
        g_ndc = grad * torch.tensor([0.5 * width, 0.5 * height], device=grad.device)
        self.grad_accum[visible] += g_ndc[visible].norm(dim=-1)
        self.denom[visible] += 1
        self.max_radii[visible] = torch.maximum(self.max_radii[visible], radii[visible].float())

    def step(self, it: int, white_bg: bool = False) -> dict:
        """Run the schedule for iteration `it`. Returns counts of what changed."""
        cfg, info = self.cfg, {}
        if cfg.start < it <= cfg.stop and it % cfg.every == 0:
            info = self.densify_and_prune(prune_big=it > cfg.reset_opacity_every)
        if it <= cfg.stop and (it % cfg.reset_opacity_every == 0 or (white_bg and it == cfg.start)):
            self.reset_opacity()
            info["reset_opacity"] = True
        return info

    @torch.no_grad()
    def densify_and_prune(self, prune_big: bool) -> dict:
        cfg = self.cfg
        avg = self.grad_accum / self.denom.clamp_min(1)
        hot = avg >= cfg.grad_threshold
        max_scale = self.g.scales.max(dim=1).values
        small = max_scale <= cfg.percent_dense * self.extent

        room = cfg.max_gaussians - len(self.g)
        clone = hot & small
        split = hot & ~small
        # respect the cap: splitting adds one net Gaussian, cloning adds one
        if clone.sum() + split.sum() > room:
            budget = max(room, 0)
            order = torch.argsort(avg, descending=True)
            keep = torch.zeros_like(hot)
            keep[order[:budget]] = True
            clone &= keep
            split &= keep

        n_clone, n_split = int(clone.sum()), int(split.sum())
        self._clone(clone)
        # _clone appended rows; extend the split mask to match
        split = torch.cat([split, torch.zeros(n_clone, dtype=torch.bool, device=split.device)])
        self._split(split)

        prune = self.g.opacities < cfg.min_opacity
        if prune_big:
            prune |= self.g.scales.max(dim=1).values > cfg.max_world_scale * self.extent
            if cfg.prune_screen:
                prune |= self.max_radii > cfg.max_screen_radius
        n_prune = int(prune.sum())
        self._keep(~prune)

        self._reset_stats()
        torch.cuda.empty_cache()
        return {"cloned": n_clone, "split": n_split, "pruned": n_prune, "total": len(self.g)}

    @torch.no_grad()
    def reset_opacity(self):
        new = inverse_sigmoid(torch.clamp(self.g.opacities, max=0.01))[:, None]
        self.g.opacity_logits.data.copy_(new)
        state = self.opt.state.get(self.g.opacity_logits)
        if state:
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()

    # -- parameter surgery ---------------------------------------------------

    def _params(self):
        return {name: getattr(self.g, name) for name in PARAM_NAMES}

    def _replace(self, name: str, new_data: torch.Tensor, state_fn):
        old = getattr(self.g, name)
        state = self.opt.state.pop(old, None)
        new = torch.nn.Parameter(new_data.contiguous())
        setattr(self.g, name, new)
        for group in self.opt.param_groups:
            group["params"] = [new if p is old else p for p in group["params"]]
        if state:
            state["exp_avg"] = state_fn(state["exp_avg"])
            state["exp_avg_sq"] = state_fn(state["exp_avg_sq"])
            self.opt.state[new] = state

    def _append(self, extra: dict[str, torch.Tensor]):
        k = len(next(iter(extra.values())))
        self.max_radii = torch.cat([self.max_radii, self.max_radii.new_zeros(k)])
        for name, t in extra.items():
            old = getattr(self.g, name).data
            k = len(t)
            self._replace(
                name, torch.cat([old, t]),
                lambda s, k=k: torch.cat([s, torch.zeros(k, *s.shape[1:], device=s.device)]),
            )

    def _keep(self, mask: torch.Tensor):
        self.max_radii = self.max_radii[mask]
        for name in PARAM_NAMES:
            self._replace(name, getattr(self.g, name).data[mask], lambda s: s[mask])

    def _clone(self, mask: torch.Tensor):
        if mask.any():
            self._append({name: p.data[mask] for name, p in self._params().items()})

    def _split(self, mask: torch.Tensor, n: int = 2):
        if not mask.any():
            return
        p = {name: t.data[mask] for name, t in self._params().items()}
        scales = torch.exp(p["log_scales"]).repeat(n, 1)
        rots = quat_to_rotmat(p["quats"]).repeat(n, 1, 1)
        offsets = torch.randn_like(scales) * scales
        means = p["means"].repeat(n, 1) + (rots @ offsets[..., None]).squeeze(-1)
        extra = {
            "means": means,
            "log_scales": torch.log(scales / (0.8 * n)),
            "quats": p["quats"].repeat(n, 1),
            "opacity_logits": p["opacity_logits"].repeat(n, 1),
            "sh_dc": p["sh_dc"].repeat(n, 1, 1),
            "sh_rest": p["sh_rest"].repeat(n, 1, 1),
        }
        self._append(extra)
        keep = torch.cat([~mask, torch.ones(n * int(mask.sum()), dtype=torch.bool,
                                             device=mask.device)])
        self._keep(keep)
