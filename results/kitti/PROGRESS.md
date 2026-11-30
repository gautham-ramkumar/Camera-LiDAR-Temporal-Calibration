# KITTI validation — progress

- [x] Downloaded KITTI raw 2011_09_26 calib + drive 0005 extract (and 0013 extract) to /workspace/kitti_data (git-ignored).
- [x] calib/kitti_data.py adapter (rectification, devkit GT, azimuth per-point time, organized 64x2048 grid).
- [x] scripts/run_kitti_calibration.py written; drive 0005 run in progress
- [ ] plots + docs/kitti_validation.md
- [x] tests/test_kitti_data.py (6 tests)
