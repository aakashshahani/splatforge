"""The scene representation: a cloud of anisotropic 3D Gaussians."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .sh import num_coeffs, rgb_to_sh


def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x / (1 - x))


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) quaternions (w, x, y, z), not necessarily normalized -> (N, 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def covariance_3d(scales: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """Sigma = R S S^T R^T for scales (N, 3) and rotations (N, 4)."""
    M = quat_to_rotmat(quats) * scales.unsqueeze(-2)  # R @ diag(s)
    return M @ M.transpose(-1, -2)


class Gaussians(nn.Module):
    """Learnable parameters, stored in unconstrained form.

    scales are stored as logs, opacities as logits, colors as SH coefficients where
    sh_dc is the degree-0 term and sh_rest holds degrees 1..max_sh_degree.
    """

    def __init__(
        self,
        means: torch.Tensor,
        log_scales: torch.Tensor,
        quats: torch.Tensor,
        opacity_logits: torch.Tensor,
        sh_dc: torch.Tensor,
        sh_rest: torch.Tensor,
        max_sh_degree: int = 3,
    ):
        super().__init__()
        self.means = nn.Parameter(means)
        self.log_scales = nn.Parameter(log_scales)
        self.quats = nn.Parameter(quats)
        self.opacity_logits = nn.Parameter(opacity_logits)
        self.sh_dc = nn.Parameter(sh_dc)
        self.sh_rest = nn.Parameter(sh_rest)
        self.max_sh_degree = max_sh_degree
        self.active_sh_degree = 0

    @classmethod
    def from_points(
        cls,
        points: np.ndarray,
        colors: np.ndarray,
        max_sh_degree: int = 3,
        init_opacity: float = 0.1,
    ) -> Gaussians:
        """One isotropic Gaussian per SfM point, sized by the distance to its neighbours."""
        from scipy.spatial import cKDTree

        n = len(points)
        # mean squared distance to the 3 nearest neighbours (k=4 includes the point itself)
        dist, _ = cKDTree(points).query(points, k=min(4, n))
        d2 = (dist[:, 1:] ** 2).mean(1) if n > 1 else np.ones(1)
        d2 = np.clip(d2, 1e-7, None)

        means = torch.tensor(points, dtype=torch.float32)
        log_scales = torch.log(torch.sqrt(torch.tensor(d2, dtype=torch.float32)))[:, None]
        log_scales = log_scales.repeat(1, 3)
        quats = torch.zeros(n, 4)
        quats[:, 0] = 1
        opacity = inverse_sigmoid(torch.full((n, 1), init_opacity))
        sh_dc = rgb_to_sh(torch.tensor(colors, dtype=torch.float32) / 255.0)[:, None, :]
        sh_rest = torch.zeros(n, num_coeffs(max_sh_degree) - 1, 3)
        return cls(means, log_scales, quats, opacity, sh_dc, sh_rest, max_sh_degree)

    def __len__(self) -> int:
        return self.means.shape[0]

    @property
    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales)

    @property
    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits).squeeze(-1)

    @property
    def sh(self) -> torch.Tensor:
        return torch.cat([self.sh_dc, self.sh_rest], dim=1)

    def step_sh_degree(self) -> None:
        self.active_sh_degree = min(self.active_sh_degree + 1, self.max_sh_degree)

    # -- PLY i/o, in the layout used by the original 3DGS code and most viewers ----------

    def save_ply(self, path) -> None:
        n = len(self)
        rest = self.sh_rest.detach().transpose(1, 2).reshape(n, -1)  # channel-major
        cols = [
            ("x", self.means[:, 0]), ("y", self.means[:, 1]), ("z", self.means[:, 2]),
            ("nx", torch.zeros(n)), ("ny", torch.zeros(n)), ("nz", torch.zeros(n)),
        ]
        cols += [(f"f_dc_{i}", self.sh_dc[:, 0, i]) for i in range(3)]
        cols += [(f"f_rest_{i}", rest[:, i]) for i in range(rest.shape[1])]
        cols += [("opacity", self.opacity_logits[:, 0])]
        cols += [(f"scale_{i}", self.log_scales[:, i]) for i in range(3)]
        cols += [(f"rot_{i}", self.quats[:, i]) for i in range(4)]
        data = np.stack([c.detach().float().cpu().numpy() for _, c in cols], axis=1)
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
        header += [f"property float {name}" for name, _ in cols] + ["end_header"]
        with open(path, "wb") as f:
            f.write(("\n".join(header) + "\n").encode("ascii"))
            f.write(data.astype("<f4").tobytes())

    @classmethod
    def load_ply(cls, path) -> Gaussians:
        with open(path, "rb") as f:
            names, n = [], None
            while True:
                raw = f.readline()
                if not raw:
                    raise ValueError(f"{path}: PLY header ends before end_header")
                line = raw.decode("ascii").strip()
                if line.startswith("element vertex"):
                    n = int(line.split()[-1])
                elif line.startswith("property"):
                    names.append(line.split()[-1])
                elif line == "end_header":
                    break
            if n is None:
                raise ValueError(f"{path}: PLY header has no 'element vertex' line")
            body = f.read(4 * n * len(names))
            if len(body) != 4 * n * len(names):
                raise ValueError(f"{path}: expected {n} splats, file is truncated")
            data = np.frombuffer(body, dtype="<f4").reshape(n, len(names))
        col = {name: torch.from_numpy(data[:, i].copy()) for i, name in enumerate(names)}

        def stack(prefix, k):
            return torch.stack([col[f"{prefix}{i}"] for i in range(k)], dim=1)

        k_rest = sum(name.startswith("f_rest_") for name in names)
        degree = round((k_rest // 3 + 1) ** 0.5) - 1
        g = cls(
            means=torch.stack([col["x"], col["y"], col["z"]], 1),
            log_scales=stack("scale_", 3),
            quats=stack("rot_", 4),
            opacity_logits=col["opacity"][:, None],
            sh_dc=stack("f_dc_", 3)[:, None, :],
            sh_rest=stack("f_rest_", k_rest).reshape(n, 3, -1).transpose(1, 2).contiguous(),
            max_sh_degree=degree,
        )
        g.active_sh_degree = degree
        return g
