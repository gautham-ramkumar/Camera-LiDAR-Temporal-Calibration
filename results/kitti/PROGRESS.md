# KITTI validation — progress

- [x] Downloaded KITTI raw 2011_09_26 calib + drives 0005 and 0013 (extract) to /workspace/kitti_data (git-ignored).
- [x] calib/kitti_data.py adapter (rectification, devkit GT, azimuth per-point time, organized 64x2048 grid).
- [x] tests/test_kitti_data.py (6 tests) + solve_joint guard test; full suite 58 passed.
- [x] solve_joint: keep best evaluated point + restart (SciPy 1.18 bounded Powell could end worse than its start).
- [x] Final runs: drive_0005 (11/12, +30 ms 4/4, -30 ms 3/4), drive_0005_small_perturbation (8/8),
      drive_0013 (0/20, edge cost not identifying on that scene), ablation_0005_local_linesearch (9/12).
- [x] docs/kitti_validation.md, plots under results/kitti/<run>/.
- [ ] Not pushed (waiting for approval). Huntington results not re-run with the solver guard.
