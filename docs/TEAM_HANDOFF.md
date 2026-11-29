# Team handoff

## Environment and workflows

From the repository root, create or update the one project environment and activate it:

```bash
conda env create -f environment.yml
conda activate vamr-project
```

If it already exists, apply spec changes with `conda env update -f environment.yml --prune`. Do not create separate HLoc or Rerun environments. Keep `PYTHONPATH=hloc` on commands that import the checked-out HLoc package.

- Event representation processing: `python scripts/analysis/build_event_representations.py` and `python scripts/analysis/visualize_event_rgb.py`.
- Localization and evaluation: prefix HLoc workflows with `PYTHONPATH=hloc`; for example, `PYTHONPATH=hloc python scripts/analysis/evaluate_event_localization.py`.
- WP2.6 diagnostics: `PYTHONPATH=hloc python scripts/analysis/diagnose_wp26_event_baseline.py --rgb-control-summary-only`.
- Rerun recording generation: `PYTHONPATH=hloc python scripts/analysis/visualize_wp2_rerun.py`.
- Rerun playback: `rerun data/01_peanuts_light/event_feature_test/wp26_diagnostics/wp2_queries.rrd`.

Recording generation writes to the existing `.rrd` path; preserve or copy it first if you need the current recording unchanged. The playback command opens an existing recording and does not regenerate project data.

The root `environment.yml` is the source of truth. It uses `pytorch`, `nvidia`, and `conda-forge` with `nodefaults` and flexible channel priority. PyTorch 2.7.1/torchvision 0.22.1 CUDA 12.8 wheels come from the official PyTorch pip index because the Conda channels do not offer that combination. The wheels bundle their CUDA runtime; a system CUDA toolkit is unnecessary, but GPU execution needs a compatible NVIDIA driver. CPU Ceres, ONNX Runtime, and PyCOLMAP builds are pinned so the current conda-forge packages do not introduce CUDA 13.x dependencies. OpenCV 5.1.0.95 is installed from pip only; Rerun SDK 0.44.0 provides both the SDK and CLI. HLoc stays on the checked-out source tree via `PYTHONPATH=hloc`, with upstream LightGlue installed into the same environment.

Building the nested COLMAP C++ checkout separately requires Ubuntu build tools and libraries appropriate to that checkout (including CMake, a C++ compiler, Boost, Eigen, Ceres, and any chosen GUI/graphics dependencies).

## Before collaborative development

1. Obtain and commit/reference the original VAMR project specification so the E2VID requirement can be settled against the source.
2. Agree on a tracked root repository while keeping `colmap/` and `hloc/` as explicit dependencies (submodules or documented pinned upstream commits). Do not absorb their build trees into the root history.
3. Keep datasets, maps, feature databases, and experiment outputs outside Git; use a shared data location or documented download process with checksums.
4. Make scripts accept a sequence root and output directory before attempting multi-sequence evaluation. Current scripts mostly hard-code `data/01_peanuts_light`.
5. Preserve the local COLMAP modifications until reviewed: `colmap/src/colmap/sfm/incremental_mapper.cc` is modified and `incremental_mapper.cc.before_pose_debug` is untracked within that nested checkout.

## Current results

Read [WP2.6_FAILURE_ANALYSIS.md](../WP2.6_FAILURE_ANALYSIS.md) first. Saved outputs and derived metrics are under `data/01_peanuts_light/event_feature_test/`; original dataset archives are under `data/`. These are local research artifacts and are intentionally ignored by the root `.gitignore`.

## Rerun recording contents

Generate with `PYTHONPATH=hloc python scripts/analysis/visualize_wp2_rerun.py`; open with `rerun data/01_peanuts_light/event_feature_test/wp26_diagnostics/wp2_queries.rrd`. Successful generation backs up the existing recording to `wp2_queries.previous.rrd` before replacement. The hierarchy separates `world/map`, `world/event_localization/ground_truth`, `world/event_localization/estimated`, and `world/event_localization/pose_comparisons`. Green means the single calibrated event-camera ground-truth pose per frame; orange means the count or time-surface estimate; muted blue means the RGB reference trajectory. The shared ground truth is not duplicated for each representation. Use the `query_frame` timeline at 500 and 1770; the static overview keeps the complete set visible. Under `world/diagnostics`, query images carry exact saved PnP inlier pixels in green, outliers in red, and a 4×4 grid, with saved inlier coverage/count/error statistics beside them.

Pose conventions follow `evaluate_event_localization.py` and `evaluate_deduplicated_pnp.py`: invert COLMAP `cam_from_world` to get camera-to-world centers/rotations; fit the map-only Umeyama Sim(3) against interpolated camera-0 ground-truth centers; align estimated camera centers and orientations with that Sim(3); convert camera-0 GT to event camera 1 with the evaluator's `T_cam1_cam0` extrinsic. Before saving, the visualization asserts that all four transformed estimates reproduce the saved position and rotation errors. No localization or evaluation outputs are changed. Screenshots, if captured, should go in `data/01_peanuts_light/event_feature_test/wp26_diagnostics/figures/`.
