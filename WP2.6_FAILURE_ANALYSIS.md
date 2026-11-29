# WP2.6: failure analysis and reproducible event localization baseline

> **Scope note:** this report describes saved trials on `01_peanuts_light` only. It does not establish general event-camera localization performance or full WP2 completion. The assignment source is not in this checkout; the E2VID statement below remains to be confirmed against the official handout. See `docs/PROJECT_AUDIT.md`.

## Scope and reproducibility

The current experiment uses `data/01_peanuts_light` and four saved event queries: `count_0500.png`, `time_0500.png`, `count_1770.png`, and `time_1770.png`. Event representations are generated from a symmetric 10 ms window (±5 ms around the RGB frame timestamp). The localization map is `reconstruction_superpoint_common` (293 registered RGB images, 7,350 3D points). It omits 22 images from the full SuperPoint reconstruction (315 images, 7,792 points) so the held-out query frames are not part of the common map.

The fixed baseline is SuperPoint keypoints/descriptors, LightGlue matching, event-camera OPENCV intrinsics from `eds_calib.yaml`, all map references, covisibility clustering, and HLoc PnP/RANSAC with a 12 px threshold. The saved query feature file has six groups, including four event queries and two RGB controls. The saved event runs retrieved all 293 map images, so retrieval did not reduce the reference set. HLoc's logged `num_matches` is the count of raw feature-to-reference observations used to form candidates; `len(points3D_ids)` is the number of 2D–3D candidate correspondences passed to PnP; `num_inliers` is the RANSAC inlier count. These values must not be conflated.

## Results

| Query | PnP candidates | Inliers | Inlier ratio | Unique inlier query points | Unique 3D points | 4×4 image cells | Convex-hull coverage | Position error | Rotation error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| count 0500 | 2,170 | 332 | 15.30% | 257 | 262 | 12/16 | 40.2% | 20.0 mm | 2.32° |
| time 0500 | 1,950 | 384 | 19.69% | 317 | 311 | 12/16 | 42.0% | 35.9 mm | 2.32° |
| count 1770 | 2,108 | 36 | 1.71% | 24 | 26 | 7/16 | 19.9% | 2,380.7 mm | 46.96° |
| time 1770 | 1,925 | 46 | 2.39% | 14 | 40 | 2/16 | 1.8% | 18,990.5 mm | 173.80° |

The event data volume does not explain the late failure: frame 500's 10 ms window has 104,874 events at 47,982 active pixels (15.6% of the image); frame 1770 has 273,815 events at 127,761 active pixels (41.6%). The late RGB map has no frame after 1710: the closest registered image to frame 1770 is 60 frame indices away. In contrast, frame 500 has a map image 5 indices away.

RGB controls were extracted and matched with the same SuperPoint/LightGlue local pipeline and all common-map references. Their poses were evaluated using the same common-map-only Sim(3) alignment, GT timestamp interpolation, and calibrated RGB-camera-0 to event-camera-1 convention as the event queries:

| RGB control | Raw reference matches | PnP candidates | Inliers | Unique inlier query points | 4×4 cells | Convex-hull coverage | Position error | Rotation error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frame 500 | 9,080 | 3,373 | 770 | 355 | 14/16 | 74.8% | 36.3 mm | 3.82° |
| frame 1770 | 7,421 | 3,687 | 170 | 133 | 15/16 | 79.2% | 25.2 mm | 4.73° |

Frame-1770 RGB localizes accurately and with broad spatial support despite fewer inliers than frame 500. Thus the common map has usable geometry at frame 1770; its 60-frame temporal gap alone does not prevent RGB localization. Event-to-RGB matching fails substantially more severely (36 or 46 inliers, only 24 or 14 unique event keypoints). The time-surface result is concentrated (2/16 cells, 4.6% bounding-box area, 1.8% convex-hull area) and is a clear false pose despite 46 RANSAC inliers. A non-null PnP return or raw inlier count alone is not a reliable success test for this cross-modal setting.

The existing successful early results are a useful positive baseline: both event representations localize frame 500 to within 36 mm and 2.4° under the current trajectory alignment. The late frame results are failures by both geometry and GT accuracy. The most reliable configuration among these four trials depends on the criterion: the 10 ms time surface at frame 500 has the strongest inlier support (384 inliers, 317 unique event keypoints, 12/16 cells), while count at frame 500 is slightly more accurate in translation (20 mm vs 36 mm). Do not claim the time surface is globally superior from this sample.

## Failure diagnosis and limitations

1. **Sparse late map support:** the reference map ends at frame 1710, leaving frame 1770 outside direct temporal coverage. Common-map support also excludes the held-out 22 images by design.
2. **Cross-modal descriptor mismatch:** the late RGB frame still finds 170 inliers, substantially above the event queries. The event images produce far fewer unique inlier keypoints and lower inlier ratios.
3. **Degenerate inlier distribution:** `time_1770` concentrates its inliers in 2 of 16 cells and only 14 unique query keypoints. Its 46 inliers do not make it trustworthy.
4. **Retrieval is currently exhaustive:** all 293 references are paired for all four event queries. This is reproducible but is not a functioning global retrieval stage; a NetVLAD or other event-appropriate retrieval experiment remains needed before claiming the full retrieval pipeline is validated.
5. **Small evaluation sample:** only two timestamps and two representations are measured here. It supports a failure diagnosis, not broad claims about window length, event representation, or lighting.
6. **Pose evaluation:** map camera centers are aligned to the RGB ground-truth trajectory using a Sim(3) fitted only on registered map frames; event ground truth is converted from RGB camera 0 to event camera 1 using the supplied Kalibr extrinsics. The independent diagnostic reproduces the existing evaluator's values. The frame-500 orientation offset (~2.32°) is present for both event representations and should be kept visible as a calibration/alignment limitation.

## WP2 completion audit

| Work package | Repository evidence | Status |
|---|---|---|
| WP2.1 Event windows and representations | `build_event_representations.py` creates polarity-agnostic count images and last-event time surfaces using timestamp-centered ±5 ms windows. Four representation panels and seven RGB/event comparisons are saved. Window counts were independently checked at frames 500 and 1770. | Implemented and demonstrated on selected frames. No broad window-length sweep or persistent per-query metadata table exists. |
| WP2.2 Features and map candidates | SuperPoint features for event queries and map frames are saved. Event runner creates all query-to-map pairs against all 293 map images. | Local features and candidate matching work. Retrieval is exhaustive and remains an acknowledged baseline limitation. |
| WP2.3 Event-to-RGB correspondences | `event_to_map_matches.h5` and HLoc logs preserve local matches, map 3D point candidates, reference support and RANSAC masks. | Implemented for the four selected event queries; detailed support audited here. |
| WP2.4 Pose estimation | HLoc/PyCOLMAP estimates poses for all four queries with a 12 px PnP-RANSAC threshold. | Pipeline executes, but both frame-1770 estimates are false localizations by GT accuracy and spatial support. |
| WP2.5 Ground-truth evaluation | `evaluate_event_localization.py` evaluates against interpolated GT using map-only Sim(3) and calibrated sensor extrinsics. Its event errors are reproduced here. | Evaluator implemented and cross-checked; event evaluation has only two timestamps. This sample is sufficient for the WP2.6 failure diagnosis, not broad performance claims. |
| WP2.6 Failure analysis | This report, query diagnostics, window quality, RGB controls, and correspondence support artifacts are under `event_feature_test/wp26_diagnostics/`. | Substantially complete for the saved baseline and query set. |

**Remaining blocker to declaring the full WP2 complete:** the project description defines WP2.2–2.5 around event-window intensity reconstruction with pretrained E2VID, then localization. The repository contains count/time-surface representations and SuperPoint/LightGlue localization, but no E2VID implementation/weights, reconstructed intensity images, or E2VID localization/evaluation outputs. The current work is a reproducible representation-based localization baseline, not yet the specified E2VID baseline. A small event-query set is also a limitation, but does not prevent closing WP2.6's current failure analysis.

## Secondary COLMAP pair triangulation issue

For frames 1715 and 1735, the saved mapper log confirms 51 verified two-view inlier matches. Initial triangulation adds 64 observations (32 two-view 3D points); the second image adds zero more. These frames are not used in the 293-image common map or the four event runs. More importantly, the RGB frame-1770 control localizes accurately against that common map (25.2 mm / 4.73°). The 32/51 pair result therefore does not materially change the late event failure conclusion. Record it as a secondary SfM triangulation limitation and stop investigating it for WP2 closure.

## Reproduction

From the repository root, activate the shared Conda environment:

```bash
conda activate vamr-project
PYTHONPATH=hloc python scripts/analysis/diagnose_wp26_event_baseline.py
PYTHONPATH=hloc python scripts/analysis/evaluate_event_localization.py
PYTHONPATH=hloc python scripts/analysis/diagnose_wp26_event_baseline.py --rgb-control-summary-only
```

The first command audits saved event-localization logs without changing original experiment artifacts and writes `data/01_peanuts_light/event_feature_test/wp26_diagnostics/{report.txt,query_diagnostics.csv,pose_errors_recomputed.csv,window_quality.csv}`. It reports grid, bounding-box, and convex-hull image coverage. The evaluator prints event GT errors. The third command recomputes RGB-control GT errors and coverage from saved control logs. To regenerate RGB controls, use a fresh/empty `rgb_control` directory and run:

```bash
PYTHONPATH=hloc python scripts/analysis/diagnose_wp26_event_baseline.py --relocalize-rgb
```

It uses the already stored map SuperPoint features and writes only under `wp26_diagnostics/rgb_control/`. It computes SuperPoint features for the two RGB control frames and matches them against the 293 common-map references. The run has been completed once; outputs include RGB features, pairs, matches, poses, HLoc logs, and `rgb_control_summary.csv`.

To rerun the original event feature matching and localization, inspect `localize_events_in_common_map.py` first: its configured output path is the existing `localization_common` folder and its matcher call uses `overwrite=True`, so running that script as-is would replace the current saved match and localization outputs. Preserve those artifacts by copying the script/config to a new experiment directory or adjusting all output paths before rerunning.
