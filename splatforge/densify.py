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
    # Hard cap on the splat count. 2.5M fit Truck, Train and Playroom on a 4 GB GPU;
    # Dr Johnson ran out at 2.5M and needed 1.8M, so this is not a guarantee.
    max_gaussians: int = 2_500_000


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
        params = {name: getattr(self.g, name).data for name in PARAM_NAMES}
        clones = {name: t[clone] for name, t in params.items()}
        children = self._split_children({name: t[split] for name, t in params.items()})
        extra = {name: torch.cat([clones[name], children[name]]) for name in PARAM_NAMES}

        # prune survivors and newcomers alike, then rebuild every parameter once
        keep = ~split & ~self._prunable(params, prune_big, self.max_radii)
        new_ok = ~self._prunable(extra, prune_big, None)
        n_prune = int((~split).sum() - keep.sum()) + int((~new_ok).sum())
        extra = {name: t[new_ok] for name, t in extra.items()}
        del params, clones, children
        self._rebuild(keep, extra)

        self._reset_stats()
        torch.cuda.empty_cache()
        return {"cloned": n_clone, "split": n_split, "pruned": n_prune, "total": len(self.g)}

    def _prunable(self, p: dict, prune_big: bool, max_radii) -> torch.Tensor:
        cfg = self.cfg
        prune = torch.sigmoid(p["opacity_logits"][:, 0]) < cfg.min_opacity
        if prune_big:
            biggest = torch.exp(p["log_scales"]).max(dim=1).values
            prune |= biggest > cfg.max_world_scale * self.extent
            if cfg.prune_screen and max_radii is not None:
                prune |= max_radii > cfg.max_screen_radius
        return prune

    @staticmethod
    def _split_children(p: dict, n: int = 2) -> dict:
        """Replace each Gaussian by n samples from it, each 1.6x smaller."""
        scales = torch.exp(p["log_scales"]).repeat(n, 1)
        rots = quat_to_rotmat(p["quats"]).repeat(n, 1, 1)
        offsets = torch.randn_like(scales) * scales
        return {
            "means": p["means"].repeat(n, 1) + (rots @ offsets[..., None]).squeeze(-1),
            "log_scales": torch.log(scales / (0.8 * n)),
            "quats": p["quats"].repeat(n, 1),
            "opacity_logits": p["opacity_logits"].repeat(n, 1),
            "sh_dc": p["sh_dc"].repeat(n, 1, 1),
            "sh_rest": p["sh_rest"].repeat(n, 1, 1),
        }

    @torch.no_grad()
    def reset_opacity(self):
        new = inverse_sigmoid(torch.clamp(self.g.opacities, max=0.01))[:, None]
        self.g.opacity_logits.data.copy_(new)
        state = self.opt.state.get(self.g.opacity_logits)
        if state:
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()

    # -- parameter surgery ---------------------------------------------------

    def _rebuild(self, keep: torch.Tensor, extra: dict[str, torch.Tensor]):
        """Every parameter becomes cat(old[keep], extra), Adam moments cat(old[keep], 0).

        Each tensor is staged through host memory so the GPU never holds the old and new
        copies at the same time. On a 4 GB card that matters: degree-3 SH coefficients and
        their two Adam moments alone are about 1 GB at two million splats.
        """
        keep_cpu = keep.cpu()
        n_extra = len(next(iter(extra.values())))
        self.max_radii = torch.cat([self.max_radii[keep], self.max_radii.new_zeros(n_extra)])
        for name in PARAM_NAMES:
            old = getattr(self.g, name)
            dev = old.device
            state = self.opt.state.pop(old, None)
            data = old.detach().cpu()
            add = extra[name].cpu()
            moments = {}
            if state:
                for k in ("exp_avg", "exp_avg_sq"):
                    moments[k] = state.pop(k).cpu()
            # drop every device reference to the old tensors before allocating new ones
            slots = [(g, i) for g in self.opt.param_groups for i, q in enumerate(g["params"])
                     if q is old]
            for g, i in slots:
                g["params"][i] = data
            setattr(self.g, name, None)
            del old

            new = torch.nn.Parameter(torch.cat([data[keep_cpu], add]).to(dev).contiguous())
            del data
            setattr(self.g, name, new)
            for g, i in slots:
                g["params"][i] = new
            if state is not None:
                for k, m in moments.items():
                    state[k] = torch.cat([m[keep_cpu], m.new_zeros(n_extra, *m.shape[1:])]).to(dev)
                self.opt.state[new] = state
