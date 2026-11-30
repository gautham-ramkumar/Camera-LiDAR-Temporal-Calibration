# Validation against KITTI ground truth

The joint (R, t, Δt) calibration (`calib/joint_calib.py`) was run unchanged on
KITTI raw data, so its result could be checked against KITTI's published
calibration. All numbers come from `results/kitti/*/metrics.json`.

## Data

| | drive 0005 | drive 0013 |
|---|---|---|
| Release | `2011_09_26_drive_0005_extract` | `2011_09_26_drive_0013_extract` |
| Scans / images | 158 / 160 | 148 |
| Scene | narrow urban street: kiosk, poles, parked cars, cyclist | open road: fence, foliage, overpass |
| Speed, median (OXTS) | 4.2 m/s | 11.4 m/s |
| Yaw rate, median (OXTS) | 8.1 °/s (p95 14.2) | 0.77 °/s (p95 2.3) |
| LiDAR odometry vs OXTS speed | ratio 1.002, corr 0.997 | ratio 1.002, corr 0.995 |

The *extract* release is used because it has per-scan Velodyne
`timestamps_start/end` and raw image timestamps. Only `image_02` (left colour,
used as grayscale) and `velodyne_points` are used. The calibration is
`2011_09_26_calib.zip`. The data is git-ignored and never committed.

## Adapter (`calib/kitti_data.py`)

`KittiCache` exposes the same interface as the MCAP `BagCache` (`lidar_t`,
`cam_t`, `scan(k)`, `image(j)`). That lets `prepare_frames`,
`run_lidar_odometry`, `JointProblem` and `solve_joint` run as they are.

- **Images:** the raw 1392×512 extract frames are rectified with KITTI's own
  `K_02, D_02, R_rect_02, P_rect_02`. That gives the same 1242×375 geometry as
  the `*_sync` release. The optimiser runs pinhole (no distortion) with
  `K = P_rect_02[:, :3]`.
- **Ground truth (devkit convention):** a Velodyne point projects as
  `P_rect_02 · R_rect_00 · T_velo_to_cam · X`. With `P_rect_02 = K [I | b]` and
  `b = K⁻¹ P_rect_02[:, 3]` (the ≈6 cm cam0→cam2 baseline), the rigid
  transform being estimated is
  `T_gt = [I | b] · [R_rect_00 | 0] · T_velo_to_cam`.
  Composing the same transform the other way,
  `R_rect_02 · [R_02 | T_02] · T_velo_to_cam`, agrees to 1.5e-7° and 0.39 mm.
- **Scan layout:** KITTI stores each scan ring after ring. Rings are split
  where the stored azimuth wraps, sorted top to bottom by elevation, and
  binned into a 64 × 2048 grid. That grid feeds the existing `lidar_depth_edges`.
- **Per-point time:** KITTI gives none, so it comes from azimuth. The HDL-64E
  spins clockwise and each scan is cut facing backwards:
  `t_i = t_start + (t_end − t_start) · ((π − atan2(y, x)) mod 2π) / 2π`.
  That puts straight ahead at mid-sweep, which is when the cameras are
  triggered. The data confirms the spin direction: the best held-out cost at
  the GT pose is lower with clockwise times (0.1604 vs 0.1746 on 0005, and
  0.1440 vs 0.1479 on 0013).
- **Δt definition:** the repository convention is kept, `t_C = t_L + Δt`. An
  image stamped `s_C` was exposed at LiDAR time `s_C − Δt`. KITTI publishes no
  Δt. The reference used is the trigger reference: the median of (image
  stamp − forward-facing LiDAR time), which is **+10.51 ms**. That is
  physically where exposure should be, if the trigger-to-exposure latency is
  negligible.

## Protocol (`scripts/run_kitti_calibration.py`)

- **Train/test split:** scans are split into alternating 10-scan blocks
  (≈80 train scans and ≈70 held-out frames).
- **Perturbed starts:** each draw starts from GT perturbed by a random-axis
  rotation, a random-direction translation and a Δt offset (uniform ranges
  below, seed 2026). Training points are selected with the perturbed guess,
  so GT never leaks into point selection.
- **Solver:** each draw follows the repository's multi-start pattern. It
  starts from its own Δt guess plus Δt = −40, 0 and +40 ms, all from the
  perturbed pose, and keeps the lowest training cost. The search box is ±8°,
  ±40 cm and ±90 ms (wider than the default, so a 5° start plus a 30 ms shift
  stays strictly inside).
- **Held-out alignment:** the median edge distance in px on the test blocks.
  Test points are chosen at GT with a wide +100 px margin.
- **Converged:** rotation error < 0.5°, |t| error < 5 cm and |Δt error| < 5 ms.
- **Synthetic time shift:** +30 ms or −30 ms is added to every image stamp,
  and the change in recovered Δt is compared with the shift. The reference is
  the median Δt of the converged unshifted draws.

### Optimiser fix found during this work

With SciPy 1.18, bounded Powell does each line search as a golden-section
search over the *whole* feasible segment (`fminbound`). That search doesn't
include the current point, so on this multimodal cost it can terminate on a
point **worse than its start**. On drive 0005, a solve started at GT ended at
5.98° / 35.9 cm / Δt at the bound.

`solve_joint` now keeps the best point it has evaluated and restarts Powell
from it (`max_restarts`, default 3). It can therefore never return anything
worse than a point it has already seen. An unbounded "local" line-search
option (`bounded_line_search=False`) was also tried. It did worse: 9/12
converged on 0005 against 11/12
(`results/kitti/ablation_0005_local_linesearch/`, made with an earlier version
of the runner). The huntington results in `results/joint*` were produced
before this guard and have not been re-run.

## Results

### Drive 0005 (urban, turning)

**Solve started at GT** (where the cost minimum sits): 0.20° rotation,
1.81 cm translation (x 0.28, y 1.21, z 1.32 cm), Δt = 7.54 ms (−2.97 ms vs
the trigger reference).

**Perturbation recovery:** in the error columns, the value before the slash
is the median and the value after is the max.

| Start errors | Converged | Rotation [deg] | Translation [cm] | Δt vs trigger ref [ms] |
|---|---|---|---|---|
| 2–5°, 10–20 cm, ±50 ms (12 draws) | **11/12** | 0.21 / 0.33 | 1.95 / 4.91 | −2.75 / −3.81 |
| 1–2°, 5–10 cm, ±50 ms (8 draws) | **8/8** | 0.21 / 0.22 | 1.94 / 2.18 | −2.78 / −3.08 |

The rows above cover converged draws only.

- **2–5° run, converged draws:** the mean signed translation error is
  x +0.58, y +1.46 and z +1.44 cm, and the mean signed Δt error is −2.92 ms.
- **2–5° run, all 12 draws:**
  - Rotation is 0.22° median and 0.68° mean.
  - Translation is 2.01 cm median and 3.51 cm mean.
  - |Δt error| is 2.86 ms median and 4.46 ms mean.
- **The non-converged draw (draw 3):** it started at 4.8°, 15.6 cm and −6.7 ms
  and ended at 5.71°, 17.1 cm and +21.4 ms. Its held-out error of 1.76 px
  stands out against about 1.11 px for every converged draw, so it can be
  detected.
- **The mean starting error** in the 2–5° run was 3.88°, 14.1 cm and 17.7 ms.
- **Single start** from the perturbed guess only, without the extra Δt starts:
  the median is 0.69°, 6.5 cm and 3.2 ms, so the multi-start matters.

**Synthetic time shift** (4 perturbed draws each, 2–5° / 10–20 cm starts):

| Injected | Converged | Recovered shift [ms] | Rotation [deg] | Translation [cm] |
|---|---|---|---|---|
| +30 ms | 4/4 | +29.93 ± 0.24 (median +30.01) | 0.20 (max 0.22) | 1.82 (max 1.95) |
| −30 ms | 3/4 | −29.97 ± 0.18 (median −30.02) | 0.19 (max 0.22) | 1.67 (max 1.88) |

The only failure is the same hard draw 3. A 1-D Δt profile at the GT pose
(held-out frames, 5 ms grid) has its minimum at +10, +40 and −20 ms for
shifts of 0, +30 and −30 ms.

**Edge alignment on held-out frames** (median px):

| At GT | At estimate (converged, median) | At the perturbed start (median) |
|---|---|---|
| 1.149 | 1.108 | 2.046 |

The estimate scores slightly *below* GT on this cost. The cost is minimised
about 0.2° / 2 cm away from KITTI's calibration.

### Drive 0013 (open road, fast, almost straight): fails

- **Convergence:** 0/12 base draws, 0/4 at +30 ms and 0/4 at −30 ms.
- **Errors:** the median final error is 4.77°, 27.0 cm and |Δt| 28.9 ms. That
  is no better than the start (3.88°, 14.1 cm and 17.7 ms on average).
- **GT start:** even the solve started at GT drifts, to 5.18°, 38.5 cm and
  Δt 86 ms.
- **Diagnosis:** this is the cost, not the optimiser. The held-out edge
  distance at these wrong poses is 1.15–1.24 px, while GT scores 1.17 px. The
  GT-start drift scores 1.13 px, lower than GT. So the edge cost cannot tell
  them apart. Likely reasons:
  - Most LiDAR edges fall on a chain-link fence and foliage, whose dense image
    edges give a small distance-transform value almost anywhere.
  - There are about 210–240 edge points per frame, against about 310–380 on 0005.
  - Fast, nearly straight driving (11.4 m/s, yaw rate 0.8 °/s) couples Δt with
    forward translation: 10 ms is 11 cm along the camera z axis.
- **Δt alone:** at the fixed GT pose, the Δt profile still has its minimum at
  +10 ms and moves to +40 and −20 ms with the shifts. Only the joint problem
  is unidentifiable here.

## Takeaways

- On a scene with structure and turning (0005), the method recovers KITTI's
  extrinsic to about **0.2° and 2 cm** from starts up to 5° and 20 cm. It
  converged in 11/12 draws at 2–5° and 8/8 at 1–2°.
- The Δt it finds sits about **3 ms** before the trigger reference. Injected
  ±30 ms shifts are recovered to within **0.1 ms** on average.
- It needs scene structure and rotation. On a fast, straight road lined with
  foliage and fences (0013), the edge cost is flat across a 5° / 40 cm region
  and the method should not be trusted. Held-out px does not flag this case,
  because wrong poses score as well as GT.
- A failure can be flagged when held-out px is clearly worse than other
  starts (0005), but not when the cost itself is flat (0013).

## Reproduce

```bash
python scripts/run_kitti_calibration.py --drive-dir <kitti>/2011_09_26/2011_09_26_drive_0005_extract \
    --calib-dir <kitti>/2011_09_26 --out results/kitti/drive_0005 --direction-check
python scripts/run_kitti_calibration.py ... --out results/kitti/drive_0005_small_perturbation \
    --rot-deg 1 2 --trans-cm 5 10 --draws 8 --shifts
python scripts/kitti_overlay.py 2011_09_26_drive_0005_extract results/kitti/drive_0005 <kitti>/2011_09_26
```

Runtimes on 8 CPUs (7 workers):

| Run | Wall time | Solves |
|---|---|---|
| drive 0005 | 998 s | 92 |
| drive 0013 | 609 s | 92 |
| 0005 small perturbation | 420 s | 36 |

Plots are in `results/kitti/<run>/`:

- `errors_per_draw.png`: start vs final error per draw, with non-converged
  draws in red.
- `overlay_before_after.jpg`: start, estimate and GT on one held-out frame.
- `dt_profile.png`: Δt profile at the GT pose for each shift.

For 0013, the overlay's "joint estimate" panel shows a non-converged result.
