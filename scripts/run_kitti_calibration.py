#!/usr/bin/env python3
"""Validate the joint (R, t, Δt) calibration against KITTI raw ground truth.

    python scripts/run_kitti_calibration.py \
        --drive-dir /workspace/kitti_data/2011_09_26/2011_09_26_drive_0005_extract \
        --calib-dir /workspace/kitti_data/2011_09_26 --out results/kitti/drive_0005

The optimiser (:func:`calib.joint_calib.solve_joint`) and frame builder
(:func:`calib.joint_data.prepare_frames`) are used unchanged; only the data
source (:class:`calib.kitti_data.KittiCache`) is new.

Experiments
-----------
A. GT start: solve from the ground truth itself (where does the cost minimum sit?).
B. Perturbation recovery: start from GT perturbed by a random 2–5° rotation,
   10–20 cm translation and a ±50 ms time offset; frames are selected with the
   *perturbed* guess (no GT leaks into point selection). Each draw runs the
   repository's multi-start pattern (its own Δt guess plus Δt = −40/0/+40 ms)
   and keeps the lowest cost.
C. Synthetic time shift: add a known offset to every image stamp and check the
   recovered Δt moves by the same amount.
Held-out alignment is the median edge distance (px) on the test blocks.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calib import joint_calib as jc  # noqa: E402
from calib.joint_data import prepare_frames  # noqa: E402
from calib.kitti_data import (KittiCache, gt_lidar_to_rect_cam2, gt_lidar_to_rect_cam2_alt,  # noqa: E402
                              load_velodyne, read_timestamps)
from calib.lidar_odometry import run_lidar_odometry  # noqa: E402
from calib.trajectory import Trajectory  # noqa: E402

#: wider than the repo default (±5°, ±0.40 m, ±60 ms) so a 5° start error plus
#: an injected shift stays strictly inside the search box.
KITTI_BOUNDS = (
    np.array([-np.radians(8)] * 3 + [-0.40] * 3 + [-0.090]),
    np.array([np.radians(8)] * 3 + [0.40] * 3 + [0.090]),
)
START_DTS = (-0.040, 0.0, 0.040)
G: dict = {}


# ----------------------------------------------------------------------------- helpers
def _convert(args):
    path, out = args
    if not Path(out).is_file():
        np.save(out, load_velodyne(path))
    return out


def ensure_npy(cache: KittiCache, workers: int):
    tasks = [(str(f), str(cache.cache_dir / f"velo_{k:06d}.npy")) for k, f in enumerate(cache._velo_files)]
    with mp.get_context("fork").Pool(workers) as pool:
        pool.map(_convert, tasks)


def odometry(cache: KittiCache, path: Path) -> Trajectory:
    if path.is_file():
        d = np.load(path)
        return Trajectory(d["times"], d["rotations"], d["positions"])

    def load(k):
        p = cache.raw_points(k)[:, :3].astype(np.float64)
        return p[::4], cache.point_times(k, p)[::4], float(cache.lidar_t[k])

    half = float(np.median(cache.lidar_t_end - cache.lidar_t)) / 2
    traj, info = run_lidar_odometry(len(cache.lidar_t), load, sweep_mid=half, verbose=False)
    np.savez(path, times=traj.times, rotations=traj.rotations, positions=traj.positions, inliers=info["inliers"])
    return traj


def ego_check(cache: KittiCache, traj: Trajectory) -> dict:
    files = sorted((cache.drive_dir / "oxts" / "data").glob("*.txt"))
    ox = np.array([np.loadtxt(f) for f in files])
    t = read_timestamps(cache.drive_dir / "oxts" / "timestamps.txt")[: len(ox)]
    m = (t > traj.times[1]) & (t < traj.times[-2])
    w, v = traj.velocity_at(t[m])
    sp = np.linalg.norm(v, axis=1)
    gs = np.hypot(ox[m, 8], ox[m, 9])
    return {
        "odom_speed_median_mps": float(np.median(sp)),
        "oxts_speed_median_mps": float(np.median(gs)),
        "odom_vs_oxts_speed_corr": float(np.corrcoef(sp, gs)[0, 1]),
        "odom_vs_oxts_speed_median_ratio": float(np.median(sp / np.maximum(gs, 0.1))),
        "odom_yaw_rate_median_dps": float(np.degrees(np.median(np.linalg.norm(w, axis=1)))),
        "oxts_yaw_rate_median_dps": float(np.degrees(np.median(np.abs(ox[m, 19])))),
        "oxts_yaw_rate_p95_dps": float(np.degrees(np.percentile(np.abs(ox[m, 19]), 95))),
    }


def trigger_reference_dt(cache: KittiCache) -> float:
    """Median (image stamp − forward-facing LiDAR time) over matched pairs."""
    d = cache.cam_t_raw[:, None] - cache.lidar_t_mid[None, :]
    j = np.argmin(np.abs(d), axis=1)
    dd = d[np.arange(len(j)), j]
    return float(np.median(dd[np.abs(dd) < 0.05]))


def errors(T_est, dt_est, T_gt, dt_ref):
    """Errors in the camera frame: geodesic rotation (deg), translation (cm), Δt (ms)."""
    rot = jc.rotation_angle_deg(T_est[:3, :3], T_gt[:3, :3])
    dtr = 100.0 * (T_est[:3, 3] - T_gt[:3, 3])
    return {"rot_deg": float(rot), "trans_cm": float(np.linalg.norm(dtr)),
            "tx_cm": float(dtr[0]), "ty_cm": float(dtr[1]), "tz_cm": float(dtr[2]),
            "dt_ms": float(1e3 * (dt_est - dt_ref))}


def random_perturbation(rng, rot_deg=(2, 5), trans_m=(0.10, 0.20), dt_s=0.050):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    dv = rng.normal(size=3)
    dv /= np.linalg.norm(dv)
    return (Rotation.from_rotvec(ax * np.radians(rng.uniform(*rot_deg))).as_matrix(),
            dv * rng.uniform(*trans_m), float(rng.uniform(-dt_s, dt_s)))


def perturb(T_gt, dR, dtr):
    T = np.eye(4)
    T[:3, :3] = dR @ T_gt[:3, :3]
    T[:3, 3] = T_gt[:3, 3] + dtr
    return T


# ----------------------------------------------------------------------------- workers
def _solve_task(task):
    """One (draw, start) solve. Frames are selected with the draw's own initial guess."""
    key, T0, dt_init, dt_start = task
    cache, traj, K = G[key]["cache"], G["traj"], G["K"]
    frames = prepare_frames(cache, traj, G["train_idx"], K, T0, dt_init, margin_px=-20.0)
    P = jc.JointProblem(frames, traj, K, T0)
    x0 = np.zeros(7)
    x0[6] = dt_start
    s = jc.solve_joint(P, x0, bounds=KITTI_BOUNDS, maxfev=6000,
                       bounded_line_search=G["bounded_line_search"])
    T_hat, dt_hat = s.pose(T0)
    return {"T": T_hat, "dt": dt_hat, "cost": float(s.cost), "nfev": int(s.nfev), "n_frames": len(frames),
            "n_points": int(P.n_points), "at_bound": [k for k, v in s.at_bound.items() if v],
            "dt_start": float(dt_start)}


def test_median(key, T, dt):
    P = G[key]["Ptest"]
    x = jc.pose_to_params(T, dt, P.T0)
    return P.median_distance(x)


# ----------------------------------------------------------------------------- plots
def overlay_img(cache, P, f, T, dt, label):
    img = cv2.cvtColor(cache.image(f.cam_idx), cv2.COLOR_GRAY2BGR)
    img = (img * 0.7).astype(np.uint8)
    x = jc.pose_to_params(T, dt, P.T0)
    R, t, dtt = jc.params_to_pose(x, P.T0)
    u, v, good = P.project(f, R, t, dtt)
    d, inside = P.frame_distances(f, R, t, dtt)
    for a, b, dd, ok in zip(u, v, d, inside):
        if ok:
            col = (0, 255, 0) if dd < 2 else ((0, 255, 255) if dd < 5 else (0, 0, 255))
            cv2.circle(img, (int(a), int(b)), 2, col, -1)
    med = float(np.median(d[inside])) if inside.any() else float("nan")
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(img, f"{label}   median edge distance {med:.2f} px", (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive-dir", required=True)
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=12)
    ap.add_argument("--shift-draws", type=int, default=4, help="perturbed draws per synthetic shift")
    ap.add_argument("--shifts", type=float, nargs="*", default=[0.030, -0.030])
    ap.add_argument("--block", type=int, default=10, help="scans per alternating train/test block")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--direction-check", action="store_true", help="also score the wrong spin direction")
    ap.add_argument("--line-search", choices=("bounded", "local"), default="bounded",
                    help="Powell line search: SciPy bounded (repo default) or local Brent with a wall")
    ap.add_argument("--rot-deg", type=float, nargs=2, default=[2.0, 5.0], help="perturbation rotation range")
    ap.add_argument("--trans-cm", type=float, nargs=2, default=[10.0, 20.0], help="perturbation translation range")
    ap.add_argument("--dt-ms", type=float, default=50.0, help="perturbation Δt half-range")
    args = ap.parse_args()

    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")

    cache = KittiCache(args.drive_dir, args.calib_dir)
    ensure_npy(cache, args.workers)
    traj = odometry(cache, cache.cache_dir / "odometry_cw.npz")
    ego = ego_check(cache, traj)
    print("ego-motion vs OXTS:", json.dumps(ego), flush=True)

    K = cache.K
    T_gt = gt_lidar_to_rect_cam2(cache.calib)
    T_alt = gt_lidar_to_rect_cam2_alt(cache.calib)
    gt_consistency = {"rot_deg": jc.rotation_angle_deg(T_gt[:3, :3], T_alt[:3, :3]),
                      "trans_mm": float(1e3 * np.linalg.norm(T_gt[:3, 3] - T_alt[:3, 3]))}
    dt_ref = trigger_reference_dt(cache)
    print(f"GT devkit vs alt composition: {gt_consistency}; trigger reference dt = {dt_ref*1e3:+.2f} ms", flush=True)

    n = len(cache.lidar_t)
    idx = np.arange(2, n - 2)
    blk = ((idx - idx[0]) // args.block) % 2
    train_idx, test_idx = idx[blk == 0], idx[blk == 1]

    G.update(traj=traj, K=K, train_idx=train_idx, bounded_line_search=(args.line_search == "bounded"))

    def setup(key, shift):
        c = cache if shift == 0.0 else KittiCache(args.drive_dir, args.calib_dir, image_time_shift=shift)
        # Held-out frames: points selected at GT with a wide +100 px margin so the
        # metric is not restricted to points that already land inside the image at GT.
        test = prepare_frames(c, traj, test_idx, K, T_gt, dt_ref + shift, margin_px=100.0)
        G[key] = {"cache": c, "shift": shift, "Ptest": jc.JointProblem(test, traj, K, T_gt)}

    setup("base", 0.0)
    for s in args.shifts:
        setup(f"shift_{s*1e3:+.0f}ms", s)
    Ptest = G["base"]["Ptest"]
    print(f"frames: train {len(train_idx)} scans, test {len(Ptest.frames)} frames ({Ptest.n_points} pts)", flush=True)

    # ---------------------------------------------------------------- Δt profile at the GT pose
    grid = np.arange(-0.080, 0.0801, 0.005)
    profiles = {}
    for key in ["base"] + [k for k in G if k.startswith("shift_")]:
        P = G[key]["Ptest"]
        P.cauchy_px = 5.0
        profiles[key] = [float(P.cost(np.r_[0, 0, 0, 0, 0, 0, d]) / P.n_points) for d in grid]
    prof_min = {k: float(grid[int(np.argmin(v))]) for k, v in profiles.items()}
    print("dt profile minimum at GT pose (ms):", {k: v * 1e3 for k, v in prof_min.items()}, flush=True)

    direction = None
    if args.direction_check:
        c_ccw = KittiCache(args.drive_dir, args.calib_dir, clockwise=False)
        traj_ccw = odometry(c_ccw, cache.cache_dir / "odometry_ccw.npz")
        fr_ccw = prepare_frames(c_ccw, traj_ccw, test_idx, K, T_gt, dt_ref, margin_px=100.0)
        P_ccw = jc.JointProblem(fr_ccw, traj_ccw, K, T_gt)
        prof_ccw = [float(P_ccw.cost(np.r_[0, 0, 0, 0, 0, 0, d]) / P_ccw.n_points) for d in grid]
        direction = {"clockwise_min_cost": float(min(profiles["base"])),
                     "counterclockwise_min_cost": float(min(prof_ccw)),
                     "clockwise_dt_at_min_ms": prof_min["base"] * 1e3,
                     "counterclockwise_dt_at_min_ms": float(grid[int(np.argmin(prof_ccw))] * 1e3)}
        print("spin direction check:", direction, flush=True)

    # ---------------------------------------------------------------- tasks
    rng = np.random.default_rng(args.seed)
    tasks, meta = [], []
    # A: GT start (base + shifts)
    for key in ["base"] + [k for k in G if k.startswith("shift_")]:
        sh = G[key]["shift"]
        for ds in (dt_ref + sh,) + START_DTS:
            tasks.append((key, T_gt, dt_ref + sh, ds))
            meta.append(("gt_start", key, -1, ds == dt_ref + sh))
    # B: perturbation draws on base
    draws = []
    for i in range(args.draws):
        dR, dtr, ddt = random_perturbation(rng, tuple(args.rot_deg), tuple(np.array(args.trans_cm) / 100.0),
                                           args.dt_ms / 1e3)
        T0 = perturb(T_gt, dR, dtr)
        dt0 = dt_ref + ddt
        draws.append((T0, dt0))
        for ds in (dt0,) + START_DTS:
            tasks.append(("base", T0, dt0, ds))
            meta.append(("draw", "base", i, ds == dt0))
    # C: perturbed draws on shifted stamps (reuse the first draws' rotations/translations)
    for s in args.shifts:
        key = f"shift_{s*1e3:+.0f}ms"
        for i in range(min(args.shift_draws, args.draws)):
            T0, dt0 = draws[i]
            dt0s = dt0 + s
            for ds in (dt0s,) + START_DTS:
                tasks.append((key, T0, dt0s, ds))
                meta.append(("draw", key, i, ds == dt0s))
    print(f"{len(tasks)} solves on {args.workers} workers ...", flush=True)
    t1 = time.time()
    with ctx.Pool(args.workers) as pool:
        res = pool.map(_solve_task, tasks, chunksize=1)
    solve_time = time.time() - t1
    print(f"solves done in {solve_time:.0f}s", flush=True)

    # ---------------------------------------------------------------- collect
    report = {"drive": Path(args.drive_dir).name, "n_scans": n, "n_train_scans": int(len(train_idx)),
              "n_test_frames": len(Ptest.frames), "test_points": int(Ptest.n_points),
              "K_rect": K.tolist(), "T_gt_lidar_to_rect_cam2": T_gt.tolist(), "gt_consistency": gt_consistency,
              "dt_ref_trigger_ms": dt_ref * 1e3, "ego_motion": ego, "dt_profile_min_ms": {k: v * 1e3 for k, v in prof_min.items()},
              "direction_check": direction, "bounds": [b.tolist() for b in KITTI_BOUNDS]}
    gt_px = {k: test_median(k, T_gt, dt_ref + G[k]["shift"]) for k in G if k == "base" or k.startswith("shift_")}
    report["test_median_px_at_gt"] = gt_px

    gt_start = {}
    for key in ["base"] + [k for k in G if k.startswith("shift_")]:
        rs = [r for (kind, k, _, _), r in zip(meta, res) if kind == "gt_start" and k == key]
        r = min(rs, key=lambda q: q["cost"])
        if True:
            sh = G[key]["shift"]
            e = errors(r["T"], r["dt"], T_gt, dt_ref + sh)
            e.update(dt_est_ms=r["dt"] * 1e3, test_median_px=test_median(key, r["T"], r["dt"]),
                     at_bound=r["at_bound"], n_frames=r["n_frames"], n_points=r["n_points"], nfev=r["nfev"],
                     start_costs=[q["cost"] for q in rs])
            gt_start[key] = e
    report["gt_start"] = gt_start

    def collect(key, ndraw):
        rows = []
        sh = G[key]["shift"]
        for i in range(ndraw):
            rs = [(r, own) for (kind, k, j, own), r in zip(meta, res) if kind == "draw" and k == key and j == i]
            if not rs:
                continue
            T0, dt0 = draws[i]
            init = errors(T0, dt0 + (sh if key != "base" else 0.0), T_gt, dt_ref + sh)
            best = min((r for r, _ in rs), key=lambda r: r["cost"])
            single = [r for r, own in rs if own][0]
            row = {"draw": i, "init": init,
                   "multi_start": errors(best["T"], best["dt"], T_gt, dt_ref + sh),
                   "single_start": errors(single["T"], single["dt"], T_gt, dt_ref + sh),
                   "dt_est_ms": best["dt"] * 1e3,
                   "dt_est_raw_ms": best["dt"] * 1e3,
                   "test_median_px_init": test_median(key, T0, dt0 + (sh if key != "base" else 0.0)),
                   "test_median_px_est": test_median(key, best["T"], best["dt"]),
                   "best_start_dt_ms": best["dt_start"] * 1e3,
                   "at_bound": best["at_bound"], "n_frames": best["n_frames"]}
            rows.append(row)
        return rows

    def summarise(rows, field):
        out = {}
        for m in ("rot_deg", "trans_cm", "tx_cm", "ty_cm", "tz_cm", "dt_ms"):
            v = np.array([r[field][m] for r in rows])
            a = np.abs(v)
            out[m] = {"mean_abs": float(a.mean()), "median_abs": float(np.median(a)), "max_abs": float(a.max()),
                      "mean_signed": float(v.mean())}
        return out

    report["draws"] = {}
    report["summary"] = {}
    def is_ok(r):
        return r["multi_start"]["rot_deg"] < 0.5 and r["multi_start"]["trans_cm"] < 5 and abs(r["multi_start"]["dt_ms"]) < 5

    base_ref = None
    for key in ["base"] + [k for k in G if k.startswith("shift_")]:
        rows = collect(key, args.draws if key == "base" else args.shift_draws)
        ok = [r for r in rows if is_ok(r)]
        for r in rows:
            r["success"] = is_ok(r)
        if key == "base":
            # Δt the method finds on unshifted stamps: median over converged draws
            base_ref = float(np.median([r["dt_est_raw_ms"] for r in ok])) if ok else gt_start["base"]["dt_est_ms"]
            report["base_dt_estimate_ms"] = base_ref
        for r in rows:
            r["dt_shift_recovered_ms"] = r["dt_est_raw_ms"] - base_ref
        report.setdefault("success", {})[key] = {"n": len(rows), "n_success": len(ok),
                                                 "criterion": "rot<0.5 deg, |t|<5 cm, |dt err|<5 ms"}
        report["draws"][key] = rows
        report["summary"][key] = {f: summarise(rows, f) for f in ("init", "single_start", "multi_start")}
        if ok:
            report["summary"][key]["multi_start_converged_only"] = summarise(ok, "multi_start")
            report["summary"][key]["test_median_px_est_converged_median"] = float(np.median([r["test_median_px_est"] for r in ok]))
        fails = [r for r in rows if not r["success"]]
        if fails:
            report["summary"][key]["test_median_px_est_failed"] = [r["test_median_px_est"] for r in fails]
        report["summary"][key]["test_median_px_est_median"] = float(np.median([r["test_median_px_est"] for r in rows]))
        report["summary"][key]["test_median_px_init_median"] = float(np.median([r["test_median_px_init"] for r in rows]))
        if key != "base":
            rec = np.array([r["dt_shift_recovered_ms"] for r in rows if r["success"]])
            if rec.size == 0:
                rec = np.array([np.nan])
            report["summary"][key]["dt_shift_recovered_ms_median"] = float(np.median(rec))
            report["summary"][key]["dt_shift_recovered_ms_mean"] = float(rec.mean())
            report["summary"][key]["dt_shift_recovered_ms_std"] = float(rec.std(ddof=1)) if len(rec) > 1 else 0.0
    report["line_search"] = args.line_search
    report["perturbation"] = {"rot_deg": args.rot_deg, "trans_cm": args.trans_cm, "dt_ms": args.dt_ms}
    report["runtime_s"] = {"solves": solve_time, "total": time.time() - t_start, "n_solves": len(tasks)}
    (out / "metrics.json").write_text(json.dumps(report, indent=1))

    # ---------------------------------------------------------------- plots
    rows = report["draws"]["base"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    xs = np.arange(len(rows))
    for ax, (m, lab) in zip(axs, (("rot_deg", "rotation error [deg]"), ("trans_cm", "translation error [cm]"),
                                  ("dt_ms", "|Δt error| [ms]"))):
        ax.bar(xs - 0.2, [abs(r["init"][m]) for r in rows], 0.4, label="initial guess", color="#bbbbbb")
        ax.bar(xs + 0.2, [abs(r["multi_start"][m]) for r in rows], 0.4, label="joint estimate",
               color=["#1f77b4" if r["success"] else "#d62728" for r in rows])
        g = abs(gt_start["base"][m])
        ax.axhline(g, color="k", ls="--", lw=1, label="solve started at GT")
        ax.set_xlabel("draw")
        ax.set_title(lab)
        ax.set_xticks(xs)
        ax.set_yscale("log")
    axs[0].legend(fontsize=8, title="red = not converged", title_fontsize=8)
    fig.suptitle(f"KITTI {report['drive']}: perturbation recovery vs ground truth (Δt vs trigger reference {dt_ref*1e3:+.1f} ms)")
    fig.tight_layout()
    fig.savefig(out / "errors_per_draw.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for k, v in profiles.items():
        ax.plot(grid * 1e3, v, label=f"{k} (min {prof_min[k]*1e3:+.0f} ms)")
    for k in profiles:
        ax.axvline((dt_ref + G[k]["shift"]) * 1e3, ls=":", color="gray")
    ax.set_xlabel("Δt [ms]  (t_C = t_L + Δt)")
    ax.set_ylabel("robust cost per point (held-out, GT pose)")
    ax.set_title("Δt profile at the GT pose; dotted = trigger reference (+ injected shift)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "dt_profile.png", dpi=120)
    plt.close(fig)

    # overlay on the held-out frame with the most points, worst initial draw
    fi = int(np.argmax([len(f.q_point) for f in Ptest.frames]))
    f = Ptest.frames[fi]
    # largest initial error among the draws that converged (a failed draw would mislabel the panel)
    cand = [i for i, r in enumerate(rows) if r["success"]] or list(range(len(rows)))
    wi = max(cand, key=lambda i: rows[i]["init"]["rot_deg"] + rows[i]["init"]["trans_cm"] / 5)
    T0, dt0 = draws[wi]
    best = report["draws"]["base"][wi]
    rs = [r for (kind, k, j, _), r in zip(meta, res) if kind == "draw" and k == "base" and j == wi]
    rb = min(rs, key=lambda r: r["cost"])
    panels = [overlay_img(cache, Ptest, f, T0, dt0, f"initial guess (draw {wi}: {best['init']['rot_deg']:.1f} deg, "
                                                     f"{best['init']['trans_cm']:.0f} cm, {best['init']['dt_ms']:+.0f} ms)"),
              overlay_img(cache, Ptest, f, rb["T"], rb["dt"], "joint estimate"),
              overlay_img(cache, Ptest, f, T_gt, dt_ref, "KITTI ground truth")]
    cv2.imwrite(str(out / "overlay_before_after.jpg"), np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps(report["summary"], indent=1))
    print(f"total {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
