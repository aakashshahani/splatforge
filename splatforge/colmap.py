"""Readers for COLMAP sparse reconstructions (cameras, images, points3D).

Supports both the binary (.bin) and text (.txt) formats. Writers for the binary
format are included too, mostly so the readers can be round-trip tested.

Format reference: https://colmap.github.io/format.html
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# model_id -> (name, number of params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
MODEL_IDS = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}


@dataclass
class ColmapCamera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsics(self) -> tuple[float, float, float, float]:
        """Return (fx, fy, cx, cy). Only undistorted pinhole models are supported."""
        p = self.params
        if self.model == "SIMPLE_PINHOLE":
            return p[0], p[0], p[1], p[2]
        if self.model == "PINHOLE":
            return p[0], p[1], p[2], p[3]
        raise ValueError(
            f"camera model {self.model} has lens distortion; undistort the images first "
            "(colmap image_undistorter)"
        )


@dataclass
class ColmapImage:
    id: int
    qvec: np.ndarray  # world-to-camera rotation as (w, x, y, z)
    tvec: np.ndarray  # world-to-camera translation
    camera_id: int
    name: str
    xys: np.ndarray  # (K, 2) keypoint positions
    point3d_ids: np.ndarray  # (K,) -1 where the keypoint has no 3D point

    def rotation(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)


@dataclass
class ColmapPoints:
    ids: np.ndarray  # (N,)
    xyz: np.ndarray  # (N, 3) float64
    rgb: np.ndarray  # (N, 3) uint8
    error: np.ndarray  # (N,)


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


# ---------------------------------------------------------------------------
# binary


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def unpack(self, fmt: str):
        fmt = "<" + fmt
        out = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return out

    def array(self, dtype, count: int) -> np.ndarray:
        dtype = np.dtype(dtype)
        out = np.frombuffer(self.data, dtype=dtype, count=count, offset=self.pos)
        self.pos += dtype.itemsize * count
        return out

    def cstring(self) -> str:
        end = self.data.index(b"\x00", self.pos)
        s = self.data[self.pos : end].decode("utf-8")
        self.pos = end + 1
        return s


def read_cameras_binary(path: Path) -> dict[int, ColmapCamera]:
    r = _Reader(Path(path).read_bytes())
    (n,) = r.unpack("Q")
    cams = {}
    for _ in range(n):
        cam_id, model_id, w, h = r.unpack("iiQQ")
        name, nparams = CAMERA_MODELS[model_id]
        params = np.array(r.unpack("d" * nparams))
        cams[cam_id] = ColmapCamera(cam_id, name, w, h, params)
    return cams


def read_images_binary(path: Path) -> dict[int, ColmapImage]:
    r = _Reader(Path(path).read_bytes())
    (n,) = r.unpack("Q")
    images = {}
    for _ in range(n):
        image_id, qw, qx, qy, qz, tx, ty, tz, cam_id = r.unpack("idddddddi")
        name = r.cstring()
        (npts,) = r.unpack("Q")
        # each point2D is (double x, double y, int64 point3d_id), 24 bytes, packed
        rec = r.array(np.dtype([("xy", "<f8", 2), ("pid", "<i8")]), npts)
        images[image_id] = ColmapImage(
            image_id,
            np.array([qw, qx, qy, qz]),
            np.array([tx, ty, tz]),
            cam_id,
            name,
            rec["xy"].copy(),
            rec["pid"].copy(),
        )
    return images


def read_points3d_binary(path: Path) -> ColmapPoints:
    r = _Reader(Path(path).read_bytes())
    (n,) = r.unpack("Q")
    ids = np.empty(n, dtype=np.int64)
    xyz = np.empty((n, 3), dtype=np.float64)
    rgb = np.empty((n, 3), dtype=np.uint8)
    err = np.empty(n, dtype=np.float64)
    for i in range(n):
        pid, x, y, z, cr, cg, cb, e, track_len = r.unpack("QdddBBBdQ")
        ids[i] = pid
        xyz[i] = (x, y, z)
        rgb[i] = (cr, cg, cb)
        err[i] = e
        r.pos += 8 * track_len  # skip (image_id, point2d_idx) int32 pairs
    return ColmapPoints(ids, xyz, rgb, err)


def write_cameras_binary(cams: dict[int, ColmapCamera], path: Path) -> None:
    out = [struct.pack("<Q", len(cams))]
    for cam in cams.values():
        out.append(struct.pack("<iiQQ", cam.id, MODEL_IDS[cam.model], cam.width, cam.height))
        out.append(struct.pack("<" + "d" * len(cam.params), *cam.params))
    Path(path).write_bytes(b"".join(out))


def write_images_binary(images: dict[int, ColmapImage], path: Path) -> None:
    out = [struct.pack("<Q", len(images))]
    for im in images.values():
        out.append(struct.pack("<idddddddi", im.id, *im.qvec, *im.tvec, im.camera_id))
        out.append(im.name.encode("utf-8") + b"\x00")
        out.append(struct.pack("<Q", len(im.xys)))
        for (x, y), pid in zip(im.xys, im.point3d_ids):
            out.append(struct.pack("<ddq", x, y, pid))
    Path(path).write_bytes(b"".join(out))


def write_points3d_binary(points: ColmapPoints, path: Path) -> None:
    out = [struct.pack("<Q", len(points.ids))]
    for pid, p, c, e in zip(points.ids, points.xyz, points.rgb, points.error):
        out.append(struct.pack("<QdddBBBdQ", pid, *p, *c, e, 0))
    Path(path).write_bytes(b"".join(out))


# ---------------------------------------------------------------------------
# text


def _data_lines(path: Path):
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            yield line


def read_cameras_text(path: Path) -> dict[int, ColmapCamera]:
    cams = {}
    for line in _data_lines(path):
        parts = line.split()
        cam_id, model, w, h = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        cams[cam_id] = ColmapCamera(cam_id, model, w, h, np.array(parts[4:], dtype=np.float64))
    return cams


def read_images_text(path: Path) -> dict[int, ColmapImage]:
    # Two lines per image: the pose line, then the keypoints line (which may be empty,
    # so blank lines are significant here and only comments are dropped).
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    while lines and not lines[-1]:
        lines.pop()
    if len(lines) % 2:
        lines.append("")
    images = {}
    for pose, kps in zip(lines[0::2], lines[1::2]):
        parts = pose.split()
        image_id = int(parts[0])
        vals = kps.split()
        pts = np.array(vals, dtype=np.float64).reshape(-1, 3)
        images[image_id] = ColmapImage(
            image_id,
            np.array(parts[1:5], dtype=np.float64),
            np.array(parts[5:8], dtype=np.float64),
            int(parts[8]),
            " ".join(parts[9:]),
            pts[:, :2].copy(),
            np.array(vals[2::3], dtype=np.int64),
        )
    return images


def read_points3d_text(path: Path) -> ColmapPoints:
    ids, xyz, rgb, err = [], [], [], []
    for line in _data_lines(path):
        parts = line.split()
        ids.append(int(parts[0]))
        xyz.append([float(v) for v in parts[1:4]])
        rgb.append([int(v) for v in parts[4:7]])
        err.append(float(parts[7]))
    return ColmapPoints(
        np.array(ids, dtype=np.int64),
        np.array(xyz, dtype=np.float64).reshape(-1, 3),
        np.array(rgb, dtype=np.uint8).reshape(-1, 3),
        np.array(err, dtype=np.float64),
    )


# ---------------------------------------------------------------------------


def read_model(sparse_dir: Path):
    """Read cameras, images and points from a COLMAP sparse dir (bin preferred)."""
    d = Path(sparse_dir)
    if (d / "cameras.bin").exists():
        return (
            read_cameras_binary(d / "cameras.bin"),
            read_images_binary(d / "images.bin"),
            read_points3d_binary(d / "points3D.bin"),
        )
    if (d / "cameras.txt").exists():
        return (
            read_cameras_text(d / "cameras.txt"),
            read_images_text(d / "images.txt"),
            read_points3d_text(d / "points3D.txt"),
        )
    raise FileNotFoundError(f"no COLMAP model in {d}")
