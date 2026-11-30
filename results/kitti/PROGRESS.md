# KITTI validation — progress

- [x] Downloaded KITTI raw 2011_09_26 calib + drives 0005 and 0013 (extract) to /workspace/kitti_data (git-ignored).
- [x] calib/kitti_data.py adapter (rectification, devkit GT, azimuth per-point time, organized 64x2048 grid).
- [x] tests/test_kitti_data.py (6 tests) + solve_joint guard test; full suite passes.
- [x] Found + fixed: SciPy 1.18 bounded Powell can return a point worse than its start
      (fminbound line search over the whole box). solve_joint now keeps the best evaluated
      point and restarts from it. Local line-search option added (ablation, worse: 9/12).
- [x] scripts/run_kitti_calibration.py (bounded Powell, multi-start over dt, perturbed-init frame selection).
- [x] drive_0005 final run (11/12 base, 4/4 +30 ms, 3/4 -30 ms converged)
- [ ] drive_0013 and drive_0005_small_perturbation (running)
- [ ] docs/kitti_validation.md
