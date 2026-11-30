"""KITTI raw ("extract") adapter for the joint camera–LiDAR calibration.

Feeds KITTI raw drives to the unchanged joint optimiser
(:mod:`calib.joint_calib`) through the same small interface the MCAP
:class:`calib.bag_cache.BagCache` offers: ``lidar_t``, ``cam_t``, ``scan(k)``
(organized ``xyz``/``t_ns``/``range`` grids) and ``image(j)`` (grayscale).

Camera model
------------
The *extract* images are raw, distorted 1392×512 frames. They are rectified
here with KITTI's own calibration (``K_02, D_02, R_rect_02, P_rect_02``), giving
the same 1242×375 pinhole images as the ``*_sync`` release, so the optimiser
runs with zero distortion and ``K = P_rect_02[:, :3]``.

Ground truth (KITTI devkit convention)
--------------------------------------
A Velodyne point ``X`` projects into rectified image 2 as
``x = P_rect_02 · R_rect_00 · T_velo_to_cam · X``. Write
``P_rect_02 = K_rect [I | b]`` with ``b = K_rect⁻¹ P_rect_02[:, 3]``
(the ≈6 cm cam0→cam2 baseline). The rigid transform the optimiser estimates
(LiDAR → rectified camera-2 frame with intrinsics ``K_rect``) is therefore::

    T_gt = [I | b] · [R_rect_00 | 0] · T_velo_to_cam

:func:`gt_lidar_to_rect_cam2_alt` composes the same transform the other way
(``R_rect_02 · [R_02 | T_02] · T_velo_to_cam``) as a consistency check.

Time
----
KITTI gives no per-point time. The HDL-64E spins clockwise seen from above
and each scan is cut facing backwards, so a point's capture time follows from
its azimuth ``φ = atan2(y, x)``::

    t_i = t_start + (t_end − t_start) · ((π − φ) mod 2π) / 2π

i.e. ``φ = +π`` (rear-left) at ``t_start``, ``φ = 0`` (straight ahead) at
mid-sweep, ``φ = −π`` at ``t_end``. The cameras are hardware-triggered when the
scanner faces forward. ``Δt`` keeps the repository's convention
``t_C = t_L + Δt``: an image stamped ``s_C`` was exposed at LiDAR time
``s_C − Δt``. ``Δt = 0`` means "the image stamp is the exposure time on the
LiDAR clock". KITTI publishes no ground-truth Δt; only injected shifts are
checked against a known value.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

N_RINGS = 64
N_COLS = 2048


# --------------------------------------------------------------------------- calibration
def read_calib_file(path: str | Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        try:
            out[key.strip()] = np.array([float(v) for v in val.split()])
        except ValueError:
            pass  # calib_time
    return out


def load_kitti_calib(calib_dir: str | Path) -> Dict[str, np.ndarray]:
    calib_dir = Path(calib_dir)
    c2c = read_calib_file(calib_dir / "calib_cam_to_cam.txt")
    v2c = read_calib_file(calib_dir / "calib_velo_to_cam.txt")
    T_velo = np.eye(4)
    T_velo[:3, :3] = v2c["R"].reshape(3, 3)
    T_velo[:3, 3] = v2c["T"]
    return {
        "T_velo_to_cam0": T_velo,
        "R_rect_00": c2c["R_rect_00"].reshape(3, 3),
        "P_rect_02": c2c["P_rect_02"].reshape(3, 4),
        "R_rect_02": c2c["R_rect_02"].reshape(3, 3),
        "K_02": c2c["K_02"].reshape(3, 3),
        "D_02": c2c["D_02"],
        "R_02": c2c["R_02"].reshape(3, 3),
        "T_02": c2c["T_02"],
        "S_02": c2c["S_02"].astype(int),
        "S_rect_02": c2c["S_rect_02"].astype(int),
    }


def rect_intrinsics(calib: Dict[str, np.ndarray]) -> np.ndarray:
    return calib["P_rect_02"][:, :3].copy()


def gt_lidar_to_rect_cam2(calib: Dict[str, np.ndarray]) -> np.ndarray:
    """Devkit ground truth: LiDAR → rectified camera-2 frame (intrinsics ``P_rect_02[:, :3]``)."""
    P = calib["P_rect_02"]
    K = P[:, :3]
    b = np.linalg.solve(K, P[:, 3])
    T_b = np.eye(4)
    T_b[:3, 3] = b
    R0 = np.eye(4)
    R0[:3, :3] = calib["R_rect_00"]
    return T_b @ R0 @ calib["T_velo_to_cam0"]


def gt_lidar_to_rect_cam2_alt(calib: Dict[str, np.ndarray]) -> np.ndarray:
    """Same transform via the unrectified cam0→cam2 extrinsic and cam2's own rectifying rotation."""
    T02 = np.eye(4)
    T02[:3, :3] = calib["R_02"]
    T02[:3, 3] = calib["T_02"]
    Rr = np.eye(4)
    Rr[:3, :3] = calib["R_rect_02"]
    return Rr @ T02 @ calib["T_velo_to_cam0"]


# --------------------------------------------------------------------------- time
def read_timestamps(path: str | Path) -> np.ndarray:
    """KITTI ``YYYY-MM-DD HH:MM:SS.fffffffff`` lines → seconds since midnight (float64)."""
    out = []
    for line in Path(path).read_text().split("\n"):
        line = line.strip()
        if not line:
            continue
        day, clock = line.split(" ")
        hms, frac = clock.split(".")
        h, m, s = (int(v) for v in hms.split(":"))
        out.append(h * 3600 + m * 60 + s + float("0." + frac))
        datetime.strptime(day, "%Y-%m-%d")  # validate format
    return np.asarray(out, dtype=np.float64)


def azimuth_time_fraction(xyz: np.ndarray, clockwise: bool = True) -> np.ndarray:
    """Fraction of the sweep (0 = start, 0.5 = facing forward, 1 = end) from azimuth.

    ``clockwise=False`` is only a diagnostic (the wrong spin direction for the
    HDL-64E), used to confirm the convention from the data.
    """
    phi = np.arctan2(xyz[..., 1], xyz[..., 0])
    f = np.mod(np.pi - phi, 2 * np.pi) / (2 * np.pi)
    return f if clockwise else np.mod(1.0 - f, 1.0)


# --------------------------------------------------------------------------- scans
def split_rings(xyz: np.ndarray) -> np.ndarray:
    """Ring index per point for a KITTI scan stored ring after ring.

    Within a ring the stored azimuth increases (0 → 2π); a new ring starts
    where it drops by more than π.
    """
    phi = np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), 2 * np.pi)
    start = np.r_[False, np.diff(phi) < -np.pi]
    return np.cumsum(start)


def organize_scan(points: np.ndarray, t_start: float, t_end: float,
                  n_rings: int = N_RINGS, n_cols: int = N_COLS, clockwise: bool = True) -> Dict[str, np.ndarray]:
    """Unorganized KITTI points (N,≥3) → organized grids like the Ouster cache.

    Rows are rings sorted top → bottom by median elevation; columns are
    azimuth bins in sweep order. ``t_ns`` is the time after ``t_start``.
    Empty cells are NaN in ``xyz`` and 0 in ``range``.
    """
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    ring = split_rings(xyz)
    n_found = int(ring.max()) + 1
    el = np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1]))
    med = np.array([np.median(el[ring == r]) if np.any(ring == r) else -np.inf for r in range(n_found)])
    order = np.argsort(-med)                     # highest first
    row_of_ring = np.empty(n_found, dtype=np.int64)
    row_of_ring[order] = np.arange(n_found)
    row = row_of_ring[ring]
    frac_cw = azimuth_time_fraction(xyz)
    frac = frac_cw if clockwise else azimuth_time_fraction(xyz, clockwise=False)
    col = np.minimum((frac_cw * n_cols).astype(np.int64), n_cols - 1)
    rows = max(n_rings, n_found)
    grid = np.full((rows, n_cols, 3), np.nan)
    rng = np.zeros((rows, n_cols))
    tns = np.zeros((rows, n_cols), dtype=np.int64)
    r = np.linalg.norm(xyz, axis=1)
    # if two points land in one cell keep the nearer one (assign far first, near last)
    o = np.argsort(-r)
    grid[row[o], col[o]] = xyz[o]
    rng[row[o], col[o]] = r[o]
    period = float(t_end - t_start)
    tns[row[o], col[o]] = np.round(frac[o] * period * 1e9).astype(np.int64)
    return {"xyz": grid.astype(np.float32), "t_ns": tns, "range": rng.astype(np.float32)}


def load_velodyne(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".bin":
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return np.loadtxt(path, dtype=np.float32).reshape(-1, 4)


class KittiCache:
    """BagCache-like view of one KITTI raw *extract* drive.

    ``lidar_t`` holds scan **start** times (like the Ouster header stamp), so
    ``lidar_t[k] + t_ns·1e-9`` is each point's absolute capture time.
    ``image_time_shift`` adds a synthetic offset (s) to every image stamp, to
    test temporal recovery against a known value.
    """

    def __init__(self, drive_dir: str | Path, calib_dir: str | Path,
                 cache_dir: Optional[str | Path] = None, image_time_shift: float = 0.0,
                 clockwise: bool = True):
        self.drive_dir = Path(drive_dir)
        self.calib = load_kitti_calib(calib_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.drive_dir / "_calib_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        vd = self.drive_dir / "velodyne_points"
        self.lidar_t = read_timestamps(vd / "timestamps_start.txt")
        self.lidar_t_end = read_timestamps(vd / "timestamps_end.txt")
        self.lidar_t_mid = read_timestamps(vd / "timestamps.txt")
        self.cam_t_raw = read_timestamps(self.drive_dir / "image_02" / "timestamps.txt")
        self.image_time_shift = float(image_time_shift)
        self.clockwise = bool(clockwise)
        self.cam_t = self.cam_t_raw + self.image_time_shift
        self._velo_files = sorted((vd / "data").glob("*.*"))
        self._img_files = sorted((self.drive_dir / "image_02" / "data").glob("*.png"))
        n = min(len(self.lidar_t), len(self.lidar_t_end), len(self._velo_files))
        self.lidar_t, self.lidar_t_end, self._velo_files = self.lidar_t[:n], self.lidar_t_end[:n], self._velo_files[:n]
        m = min(len(self.cam_t), len(self._img_files))
        self.cam_t, self.cam_t_raw, self._img_files = self.cam_t[:m], self.cam_t_raw[:m], self._img_files[:m]
        c = self.calib
        w, h = (int(v) for v in c["S_rect_02"])
        self.K = rect_intrinsics(c)
        self._maps = cv2.initUndistortRectifyMap(c["K_02"], c["D_02"], c["R_rect_02"], c["P_rect_02"][:, :3],
                                                 (w, h), cv2.CV_32FC1)

    def raw_points(self, k: int) -> np.ndarray:
        f = self.cache_dir / f"velo_{k:06d}.npy"
        if f.is_file():
            return np.load(f)
        p = load_velodyne(self._velo_files[k])
        np.save(f, p)
        return p

    def scan(self, k: int) -> Dict[str, np.ndarray]:
        return organize_scan(self.raw_points(k), float(self.lidar_t[k]), float(self.lidar_t_end[k]),
                             clockwise=self.clockwise)

    def point_times(self, k: int, points: Optional[np.ndarray] = None) -> np.ndarray:
        """Seconds after the scan start for each raw point of scan ``k``."""
        p = self.raw_points(k) if points is None else points
        return azimuth_time_fraction(p[:, :3], self.clockwise) * self.scan_period(k)

    def scan_period(self, k: int) -> float:
        return float(self.lidar_t_end[k] - self.lidar_t[k])

    def image_raw(self, j: int) -> np.ndarray:
        return cv2.imread(str(self._img_files[j]), cv2.IMREAD_GRAYSCALE)

    def image(self, j: int) -> np.ndarray:
        """Rectified grayscale image ``j`` (same geometry as the *_sync release)."""
        return cv2.remap(self.image_raw(j), self._maps[0], self._maps[1], cv2.INTER_LINEAR)
