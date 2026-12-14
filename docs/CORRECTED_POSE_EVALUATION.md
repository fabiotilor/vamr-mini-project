> **Current evaluation decision (2026-12-13):** Released EDS poses are provisionally assumed to be RGB cam0 (`T_W_R`) and are converted once to event cam1 (`T_W_E`) with official `T_E_R` before event-camera absolute pose comparison. This is an explicit project evaluation assumption, not verified dataset provenance; the publication and inspected calibration files do not identify cam0 versus cam1. The site hand-eye transform is already present in released GT and is not reapplied. See `docs/ABSOLUTE_POSE_EVALUATION.md` for current code, gap policy, and metrics. Any numerical results in this document produced under an earlier event-frame interpretation are historical and are not validated under the current assumption until reevaluated.

# Corrected saved-pose evaluation

This is a historical evaluation for `01_peanuts_light` produced under the earlier event-frame interpretation. Its saved numerical pose metrics are not validated under the current project policy, which assumes released GT is RGB cam0 and converts it to event cam1. The official hand-eye documentation says the VRPN transform is already applied; it does not identify cam0 versus cam1. Reevaluate before using these historical metrics as current absolute pose accuracy.

## Coordinate chain

Use `T_A_B` to mean coordinates transformed from frame B into frame A. The calibrated `cam1.T_cn_cnm1` is `T_event_rgb`:

```text
T_world_event (supplied ground truth)
T_event_rgb  (eds_calib.yaml)
T_world_rgb = T_world_event @ T_event_rgb
```

RGB map cameras are aligned to derived RGB ground truth. Event PnP estimates are inverted from HLoc's `T_event_map` to `T_map_event`, mapped into the aligned world frame, and compared directly with supplied `T_world_event`. Sim(3) scale applies to camera-center translations only; its rotation applies to camera orientations. No event-camera extrinsic is applied a second time to event ground truth.

Map camera timestamps use the image frame index parsed from each map image name, looked up in `images_timestamps.txt`, then linearly interpolate GT positions and SLERP GT orientations. RGB poses are derived after interpolation. Each Sim(3) is fitted only from registered cameras in that map. Held-out query poses do not enter the fit.

## Alignment and WP1

| Evaluation map | Registered cameras | 3D points | Sim(3) scale | Rotation angle | Translation (m) | Position residual median / p95 (mm) | Rotation residual median / p95 (deg) |
|---|---:|---:|---:|---:|---|---:|---:|
| control leaveout | 308 | 7,701 | 0.471968946 | 130.701° | [2.574453, 1.756444, 1.336881] | 5.456 / 13.442 | 0.841 / 1.317 |
| before-gap leaveout | 308 | 7,611 | 0.480647424 | 130.803° | [2.545310, 1.799105, 1.342152] | 6.137 / 13.133 | 0.867 / 1.340 |
| after-gap leaveout | 307 | 7,588 | 0.480550432 | 130.809° | [2.541447, 1.777433, 1.339216] | 6.277 / 13.628 | 0.838 / 1.278 |
| WP2 common map | 293 | 7,350 | 0.475230826 | 127.769° | [2.552042, 1.717839, 1.350655] | 5.220 / 11.986 | 0.835 / 1.282 |

The three WP1 query windows contain 7, 7, and 8 queries (22 total). Every query is absent from its own registered leaveout map; each registered map is a subset of that experiment's retained-image list. The saved `query_pairs.txt` files were checked so every retrieval reference is retained. Per-query reference counts are in `wp1_rgb_per_query.csv`.

At the primary success threshold (position <= 0.10 m **and** rotation <= 5 degrees), all 22 RGB queries succeeded. Position error median/p95 among returned poses is 35.5/73.6 mm; rotation error median/p95 is 0.808/2.225 degrees. Recall is 17/22 (77.3%) at 5 cm and 2 degrees, and 22/22 (100%) at both 10 cm and 5 degrees and 25 cm and 10 degrees. No localization failures occurred in these saved WP1 outputs.

## WP2 diagnostic results

The four saved 10 ms event queries all have PnP pose outputs. Under the same primary pose threshold, only the two frame-500 poses succeed. The two frame-1770 PnP outputs are retained as failures rather than omitted.

| Query | Retrieved refs | PnP candidates | Inliers | Unique query points / 3D points | 4×4 cells | Position error | Rotation error | Threshold result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Count 500 | 293 | 2,170 | 332 | 257 / 262 | 12 | 20.5 mm | 0.885° | success |
| Time surface 500 | 293 | 1,950 | 384 | 317 / 311 | 12 | 36.4 mm | 0.919° | success |
| Count 1770 | 293 | 2,108 | 36 | 24 / 26 | 7 | 2.385 m | 47.83° | failure |
| Time surface 1770 | 293 | 1,925 | 46 | 14 / 40 | 2 | 19.035 m | 173.69° | failure |

This remains a two-timestamp diagnostic, not a comprehensive WP2 evaluation. Event references are exhaustive (all 293 map images), not global retrieval. E2VID reconstructions/localizations and a duration sweep are not included.

## Machine-readable artifacts and reproduction

The per-query tables, aggregate metrics, and all alignment parameters (including the exact rotation matrices and registered camera names) are under `data/01_peanuts_light/corrected_pose_evaluation_v3/`. Failed or inaccurate localizations stay in recall denominators. Error medians and p95 are calculated only over rows with a returned pose; the aggregate CSV states this explicitly.

Reproduce into a new, non-existing output directory:

```bash
PYTHONPATH=hloc:scripts/analysis conda run --no-capture-output -n vamr-project python scripts/analysis/evaluate_corrected_baselines.py --output data/01_peanuts_light/corrected_pose_evaluation_rerun
```

The command refuses to overwrite an existing directory. The event-only summary is available with:

```bash
PYTHONPATH=scripts/analysis conda run --no-capture-output -n vamr-project python scripts/analysis/evaluate_event_localization.py
```
