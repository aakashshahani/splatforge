"""Cameras and scene loading on top of a COLMAP reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import colmap


@dataclass
class Camera:
    """A pinhole camera. R, t map world points into camera space: x_cam = R @ x_world + t.

    Camera space follows the COLMAP/OpenCV convention: +x right, +y down, +z forward.
    """

    R: torch.Tensor  # (3, 3)
    t: torch.Tensor  # (3,)
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    name: str = ""

    @property
    def center(self) -> torch.Tensor:
        return -self.R.T @ self.t

    def to(self, device) -> Camera:
        return replace(self, R=self.R.to(device), t=self.t.to(device))

    def scaled(self, factor: float) -> Camera:
        """Same camera with the image resized by 1/factor."""
        w = round(self.width / factor)
        h = round(self.height / factor)
        sx, sy = w / self.width, h / self.height
        return replace(
            self, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy, width=w,
            height=h,
        )


@dataclass
class Scene:
    train_cameras: list[Camera]
    test_cameras: list[Camera]
    train_images: list[torch.Tensor]  # (H, W, 3) uint8, kept on CPU
    test_images: list[torch.Tensor]
    points: np.ndarray  # (N, 3) float32 sparse SfM points
    colors: np.ndarray  # (N, 3) uint8
    extent: float  # radius of the camera rig, used to scale learning rates/thresholds


def load_scene(
    root: str | Path, downscale: float = 1.0, test_every: int = 8, max_images: int | None = None
) -> Scene:
    """Load a scene laid out as <root>/images and <root>/sparse/0.

    Follows the usual evaluation protocol: images sorted by name, every `test_every`-th
    image is held out for testing.
    """
    root = Path(root)
    cams, images, points = colmap.read_model(root / "sparse" / "0")

    cameras, pixels = [], []
    for im in sorted(images.values(), key=lambda im: im.name):
        c = cams[im.camera_id]
        fx, fy, cx, cy = c.intrinsics()
        cam = Camera(
            R=torch.tensor(im.rotation(), dtype=torch.float32),
            t=torch.tensor(im.tvec, dtype=torch.float32),
            fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy),
            width=int(c.width), height=int(c.height), name=im.name,
        )
        img = Image.open(root / "images" / im.name).convert("RGB")
        # the images on disk can differ in size from the COLMAP camera (pre-resized sets)
        if img.size != (cam.width, cam.height):
            cam = cam.scaled(cam.width / img.size[0])
        if downscale != 1.0:
            cam = cam.scaled(downscale)
            img = img.resize((cam.width, cam.height), Image.Resampling.LANCZOS)
        cameras.append(cam)
        pixels.append(torch.from_numpy(np.asarray(img).copy()))
        if max_images and len(cameras) >= max_images:
            break

    idx = np.arange(len(cameras))
    test = idx[idx % test_every == 0] if test_every > 0 else np.array([], dtype=int)
    train = np.setdiff1d(idx, test)

    centers = torch.stack([c.center for c in cameras])
    extent = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1

    return Scene(
        train_cameras=[cameras[i] for i in train],
        test_cameras=[cameras[i] for i in test],
        train_images=[pixels[i] for i in train],
        test_images=[pixels[i] for i in test],
        points=points.xyz.astype(np.float32),
        colors=points.rgb,
        extent=extent,
    )
