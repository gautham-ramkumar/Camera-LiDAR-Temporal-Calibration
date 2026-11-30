"""Tests for the KITTI raw adapter. Synthetic inputs only; no KITTI download needed."""

import numpy as np
import pytest

from calib import kitti_data as kd
from calib.bag_cache import valid_point_times

# 2011_09_26 calibration values (calib_cam_to_cam.txt / calib_velo_to_cam.txt).
CAM_TO_CAM = """calib_time: 09-Jan-2012 13:57:47
R_rect_00: 9.999239e-01 9.837760e-03 -7.445048e-03 -9.869795e-03 9.999421e-01 -4.278459e-03 7.402527e-03 4.351614e-03 9.999631e-01
S_02: 1.392000e+03 5.120000e+02
K_02: 9.597910e+02 0.000000e+00 6.960217e+02 0.000000e+00 9.569251e+02 2.241806e+02 0.000000e+00 0.000000e+00 1.000000e+00
D_02: -3.691481e-01 1.968681e-01 1.353473e-03 5.677587e-04 -6.770705e-02
R_02: 9.999758e-01 -5.267463e-03 -4.552439e-03 5.251945e-03 9.999804e-01 -3.413835e-03 4.570332e-03 3.389843e-03 9.999838e-01
T_02: 5.956621e-02 2.900141e-04 2.577209e-03
S_rect_02: 1.242000e+03 3.750000e+02
R_rect_02: 9.998817e-01 1.511453e-02 -2.841595e-03 -1.511724e-02 9.998853e-01 -9.338510e-04 2.827154e-03 9.766976e-04 9.999955e-01
P_rect_02: 7.215377e+02 0.000000e+00 6.095593e+02 4.485728e+01 0.000000e+00 7.215377e+02 1.728540e+02 2.163791e-01 0.000000e+00 0.000000e+00 1.000000e+00 2.745884e-03
"""
VELO_TO_CAM = """calib_time: 15-Mar-2012 11:37:16
R: 7.533745e-03 -9.999714e-01 -6.166020e-04 1.480249e-02 7.280733e-04 -9.998902e-01 9.998621e-01 7.523790e-03 1.480755e-02
T: -4.069766e-03 -7.631618e-02 -2.717806e-01
"""


@pytest.fixture
def calib(tmp_path):
    (tmp_path / "calib_cam_to_cam.txt").write_text(CAM_TO_CAM)
    (tmp_path / "calib_velo_to_cam.txt").write_text(VELO_TO_CAM)
    return kd.load_kitti_calib(tmp_path)


def test_gt_reproduces_devkit_projection(calib):
    """K_rect · T_gt · X must equal the devkit's P_rect_02 · R_rect_00 · T_velo_to_cam · X."""
    T = kd.gt_lidar_to_rect_cam2(calib)
    K = kd.rect_intrinsics(calib)
    R0 = np.eye(4)
    R0[:3, :3] = calib["R_rect_00"]
    X = np.c_[np.random.default_rng(0).uniform([5, -10, -2], [40, 10, 2], (50, 3)), np.ones(50)]
    a = (K @ (T @ X.T)[:3]).T
    b = (calib["P_rect_02"] @ R0 @ calib["T_velo_to_cam0"] @ X.T).T
    np.testing.assert_allclose(a[:, :2] / a[:, 2:], b[:, :2] / b[:, 2:], atol=1e-6)
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-5)


def test_gt_alternative_composition_agrees(calib):
    A = kd.gt_lidar_to_rect_cam2(calib)
    B = kd.gt_lidar_to_rect_cam2_alt(calib)
    assert np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1))) < 1e-3
    assert np.linalg.norm(A[:3, 3] - B[:3, 3]) < 1e-3  # sub-mm


def test_read_timestamps(tmp_path):
    p = tmp_path / "ts.txt"
    p.write_text("2011-09-26 13:04:31.973780091\n2011-09-26 13:04:32.077098062\n")
    t = kd.read_timestamps(p)
    assert t[0] == pytest.approx(13 * 3600 + 4 * 60 + 31.973780091, abs=1e-6)
    assert t[1] - t[0] == pytest.approx(0.103317971, abs=1e-6)


def test_azimuth_time_fraction_clockwise():
    pts = np.array([[-1.0, 1e-6, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0], [-1, -1e-6, 0]])
    f = kd.azimuth_time_fraction(pts)
    np.testing.assert_allclose(f, [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-5)
    g = kd.azimuth_time_fraction(pts, clockwise=False)
    np.testing.assert_allclose(g[1:4], [0.75, 0.5, 0.25], atol=1e-5)


def _synthetic_scan(n_rings=8, n_az=500):
    """Rings stored one after another with azimuth increasing (like KITTI files)."""
    pts = []
    for r in range(n_rings):
        el = np.radians(2.0 - 3.0 * r)
        az = np.linspace(0, 2 * np.pi, n_az, endpoint=False) + 1e-3
        az = np.where(az > np.pi, az - 2 * np.pi, az)
        rng = 10.0 + r
        pts.append(np.c_[rng * np.cos(el) * np.cos(az), rng * np.cos(el) * np.sin(az),
                         rng * np.sin(el) * np.ones_like(az), np.zeros_like(az)])
    return np.vstack(pts).astype(np.float32)


def test_split_rings_and_organize():
    pts = _synthetic_scan()
    ring = kd.split_rings(pts[:, :3].astype(np.float64))
    assert ring.max() + 1 == 8
    s = kd.organize_scan(pts, 100.0, 100.1, n_rings=8, n_cols=512)
    assert s["xyz"].shape == (8, 512, 3)
    # top row is the highest ring, ranges grow with ring index in this synthetic scan
    r_row = np.nanmedian(np.where(s["range"] > 0, s["range"], np.nan), axis=1)
    assert np.all(np.diff(r_row) > 0)
    # per-point time inside the sweep and monotone across azimuth columns
    ok = s["range"] > 0
    assert valid_point_times(s["t_ns"][ok]).all()
    t_row = s["t_ns"][0][ok[0]]
    assert np.all(np.diff(t_row) >= 0)
    assert t_row.max() * 1e-9 <= 0.1 + 1e-9


def test_organize_keeps_nearest_in_cell():
    pts = np.array([[10.0, 0.0, 0.0, 0], [5.0, 0.0, 0.0, 0], [0.0, 10.0, 0.0, 0]], np.float32)
    s = kd.organize_scan(pts, 0.0, 0.1, n_rings=1, n_cols=64)
    assert np.nanmin(np.where(s["range"] > 0, s["range"], np.nan)) == pytest.approx(5.0)
    assert int((s["range"] > 0).sum()) == 2
