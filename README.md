# Camera–LiDAR Joint Spatial–Temporal Calibration

Targetless calibration that estimates a camera–LiDAR **rotation R, translation t and time offset Δt together in one optimiser**, by aligning image edges with LiDAR depth edges while undoing the motion blur of each LiDAR sweep point by point.

- No calibration target, no learned features: natural edges from normal driving.
- Joint estimate, so a timing error cannot hide inside the extrinsic (and vice versa).
- Validated against KITTI ground truth; developed on a real Ouster + camera recording (`huntington.mcap`).

## Key results

**KITTI raw, drive 0005** (ground truth from KITTI's published calibration; details in [docs/kitti_validation.md](docs/kitti_validation.md))

| Test | Result |
|---|---|
| Start 2–5° / 10–20 cm / ±50 ms off GT (12 draws) | **11/12 converge**; median error **0.21° / 1.95 cm**, Δt −2.75 ms vs trigger reference |
| Start 1–2° / 5–10 cm / ±50 ms off GT (8 draws) | **8/8 converge**; median error 0.21° / 1.94 cm |
| Injected image-time shift +30 / −30 ms | recovered **+29.93 ± 0.24 / −29.97 ± 0.18 ms** |
| Held-out edge alignment (median) | **1.108 px** at the estimate vs 1.149 px at KITTI ground truth |

**Own recording (`huntington.mcap`, Ouster LiDAR + 20 Hz camera, 75 s)** — no ground truth; train 0–50 s, held-out 52–75 s; ± is 1σ frame bootstrap.

| | Held-out edge distance | Held-out fast turns (≥ 8 °/s) |
|---|---|---|
| Initial guess | 4.68 px | 5.54 px |
| Old two-stage pipeline (stamp Δt, then extrinsic) | 3.98 px | 6.43 px |
| Joint (R, t, Δt), pinhole | 3.25 px | 4.29 px |
| **Joint + lens distortion (k1, k2)** | **2.85 px** | **3.52 px** |

Final estimate (joint + distortion): **Δt = +16.94 ± 2.42 ms**, k1 = −0.344 ± 0.022, k2 = +0.079 ± 0.022. The Δt cost profile has a single minimum, removing the old −120 ms alias. Why this differs from the −19.49 ms stamp offset: [docs/time_offset_reconciliation.md](docs/time_offset_reconciliation.md).

**Limitation.** On KITTI drive 0013 (fast, almost straight road lined with fence and foliage) the edge cost is degenerate: wrong poses score as well as ground truth and **0/12 draws converge**. The method needs scene structure and some turning; see [docs/kitti_validation.md](docs/kitti_validation.md#drive-0013-open-road-fast-almost-straight-fails).

## Figures

<table>
  <tr>
    <th width="50%">KITTI drive 0005 (ground truth available)</th>
    <th width="50%">huntington.mcap (own recording)</th>
  </tr>
  <tr>
    <td><img src="results/kitti/drive_0005/overlay_before_after.jpg" alt="KITTI 0005: perturbed start, joint estimate, ground truth"></td>
    <td><img src="results/joint_distortion/overlays/overlay_00_t073p5s_test_yaw47dps.png" alt="huntington held-out frame at 47 deg/s: initial, two-stage, joint pinhole, joint k1_k2"></td>
  </tr>
  <tr>
    <td><sub>Held-out frame. Top to bottom: perturbed start, joint estimate, KITTI ground truth. Green &lt; 2 px, yellow &lt; 5 px, red &ge; 5 px from the nearest image edge.</sub></td>
    <td><sub>Held-out frame during a 47 °/s turn. Left to right: initial guess, old two-stage, joint pinhole, joint + distortion (median 4.47 / 6.58 / 2.79 / 2.73 px on this frame).</sub></td>
  </tr>
  <tr>
    <td><img src="results/kitti/drive_0005/dt_profile.png" alt="KITTI dt cost profile at the GT pose for 0 and +/-30 ms injected shifts"></td>
    <td><img src="results/joint_distortion/dt_profile.png" alt="huntington dt cost profile, pose fixed and pose re-optimised"></td>
  </tr>
  <tr>
    <td><sub>Δt cost at the ground-truth pose: the minimum moves by the injected ±30 ms (5 ms grid).</sub></td>
    <td><sub>Δt cost with the pose fixed (left) and re-optimised (right): a single minimum near +16.9 ms; the old −120 ms alias is gone.</sub></td>
  </tr>
</table>

<details>
<summary><b>How it works</b></summary>

1. **Ego-motion.** Scan-to-map LiDAR odometry gives a continuous trajectory (checked against GPS / OXTS speed).
2. **Per-point deskew.** Each LiDAR point is moved from its own capture time to the image exposure time `s_C − Δt` along that trajectory.
3. **Edge cost.** Foreground LiDAR depth edges are projected into the image and scored on a distance transform of Canny edges, under a robust Cauchy loss (5 px).
4. **Joint optimiser.** Bounded Powell over (R, t, Δt [, k1, k2]) together, coarse-to-fine robust scale, multi-start over Δt; the lowest cost wins.
5. **Uncertainty and checks.** Frame bootstrap, Δt cost profiles, held-out edge distance, semi-synthetic recovery.

Time convention: `t_C = t_L + Δt`, i.e. an image stamped `s_C` was exposed at LiDAR time `s_C − Δt`.

</details>

<details>
<summary><b>Quickstart: install, run on your own MCAP, run the KITTI validation</b></summary>

```bash
git clone https://github.com/gautham-ramkumar/Camera-LiDAR-Temporal-Calibration.git
cd Camera-LiDAR-Temporal-Calibration
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # unit tests, no data needed
```

**Your own MCAP recording** (topics as in `calib/bag_cache.py`):

```bash
python scripts/run_joint_calibration.py --mcap huntington.mcap --out outputs/joint
python scripts/run_joint_calibration.py --mcap huntington.mcap --dist-model k1_k2 --k2-prior 0.3 --out outputs/joint_distortion
```

**KITTI validation** (download a raw `*_extract.zip` drive and `2011_09_26_calib.zip` from the [KITTI raw page](https://www.cvlibs.net/datasets/kitti/raw_data.php) and unzip both into one folder):

```bash
python scripts/run_kitti_calibration.py \
  --drive-dir <kitti>/2011_09_26/2011_09_26_drive_0005_extract \
  --calib-dir <kitti>/2011_09_26 --out results/kitti/drive_0005 --direction-check
```

Useful options: `--draws`, `--rot-deg MIN MAX`, `--trans-cm MIN MAX`, `--dt-ms`, `--shifts`, `--workers`. A full 0005 run takes about 17 min on 8 CPUs.

</details>

<details>
<summary><b>Repository layout</b></summary>

```
calib/
  joint_calib.py      features, robust edge cost, joint (R, t, Δt[, k1, k2]) solver
  trajectory.py       SE(3) trajectory interpolation and per-point deskew
  lidar_odometry.py   scan-to-map ICP odometry
  bag_cache.py        MCAP reader/cache (Ouster cloud with per-point time, camera)
  joint_data.py       builds calibration frames from a cache
  kitti_data.py       KITTI raw adapter (rectification, ground truth, per-point time)
  ...                 legacy two-stage modules (hybrid_sync.py, scoring.py, ...)
scripts/
  run_joint_calibration.py   joint calibration + validation on an MCAP
  run_kitti_calibration.py   KITTI ground-truth experiments
  kitti_overlay.py           redraws a KITTI before/after overlay
  reconcile_time_offset.py   stamp vs estimated Δt reconciliation
results/              committed metrics and plots (joint/, joint_distortion/, kitti/)
docs/                 detailed write-ups
tests/                pytest suite
```

</details>

## Documentation

- [docs/kitti_validation.md](docs/kitti_validation.md): KITTI method, ground-truth construction, full error tables, failure analysis.
- [docs/details.md](docs/details.md): full huntington.mcap results, distortion study, confound analysis, legacy two-stage pipeline and notebook.
- [docs/time_offset_reconciliation.md](docs/time_offset_reconciliation.md): why the stamp offset (−19.49 ms) and the estimated Δt (+16.9 ms) differ.
- [papers/REFERENCES.md](papers/REFERENCES.md): related work.

<details>
<summary><b>Caveats</b></summary>

- `huntington.mcap` has no ground truth and its camera intrinsics are held fixed; its translation still needs checking against a physical mount measurement.
- KITTI has no published Δt; Δt accuracy is judged against the camera trigger time and injected shifts.
- The huntington results in `results/joint*` predate a small optimiser safeguard added during KITTI validation (keep the best evaluated point) and have not been re-run.

</details>
