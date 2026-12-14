> **Current evaluation decision (2026-12-13):** Released EDS poses are provisionally assumed to be RGB cam0 (`T_W_R`) and are converted once to event cam1 (`T_W_E`) with official `T_E_R` before event-camera absolute pose comparison. This is an explicit project evaluation assumption, not verified dataset provenance; the publication and inspected calibration files do not identify cam0 versus cam1. The site hand-eye transform is already present in released GT and is not reapplied. See `docs/ABSOLUTE_POSE_EVALUATION.md` for current code, gap policy, and metrics. Any numerical results in this document produced under an earlier event-frame interpretation are historical and are not validated under the current assumption until reevaluated.

# WP4 visual failure analysis

## Scope and method

This inspection uses the completed WP4 outputs in `data/01_peanuts_light/wp4_window_duration_sweep_gpu_v1/`. It does not rebuild the map, regenerate event images or features, rematch, or relocalize. The seven selected cases are listed in `data/01_peanuts_light/wp4_visual_failure_analysis_v1/inspected_cases.csv`.

The saved artifacts were sufficient for correspondence inspection:

- Event images from each selected representation and duration.
- `query_features.h5` with SuperPoint keypoints and descriptors.
- `query_to_map_matches.h5` with LightGlue `matches0` for all 293 map images.
- `localization_results.txt_logs.pkl` with the HLoc covisibility cluster, its query-to-3D candidate list, PnP inlier mask, database image IDs, and correspondence associations.
- The established `reconstruction_superpoint_common` COLMAP model, `hloc/map_superpoint.h5`, and original RGB map images.
- Saved localization poses and per-query result CSVs.

No targeted rerun was needed. The WP4 pipeline used 640×480 event images, SuperPoint (`nms_radius=3`, up to 4096 features, resize maximum 1024), exhaustive LightGlue matching to all 293 registered references, and HLoc covisibility-clustered PyCOLMAP localization with a 12 px RANSAC threshold. The event representations and their temporal windows are defined in `docs/WP4_WINDOW_DURATION_SWEEP.md`.

Each case figure shows the event image with detected features and saved PnP inlier/outlier assignments; a selected RGB map reference and its keypoints; and direct LightGlue tentative correspondences to that reference. Green/red/amber lines denote direct query-reference pairs mapped to PnP inliers, mapped to PnP outliers, or not present in the selected HLoc PnP set. Lines are capped at 65 per class for readability; exact counts remain in the case CSV. Correspondence status is determined by matching the query keypoint and its reference 3D point ID to the saved HLoc candidate list. Camera-pose plots use the corrected event-camera world convention. For large errors, ground truth and estimate are shown in separate local views with world-axis offsets; exact centers are in the CSV.

## Cases and observations

| Case | Representation / frame / window | Detected features | HLoc raw matches | PnP inliers / candidates | Position / rotation error | Selected-reference direct matches (inlier / outlier / unclassified) |
|---|---|---:|---:|---:|---:|---:|
| A | Time surface / 1465 / 2000 ms | 1462 | 1035 | 25 / 659 | 5004.5 m / 131.48° | 8 (3 / 5 / 0) |
| B | Time surface / 515 / 2000 ms | 1380 | 6553 | 769 / 2843 | 0.854 m / 24.69° | 318 (298 / 0 / 20) |
| C | Count / 1630 / 1000 ms | 59 | 676 | 43 / 412 | 1.8568e15 m / 157.30° | 8 (1 / 6 / 1) |
| D | Count / 1650 / 200 ms | 480 | 2890 | 100 / 1882 | 825.14 m / 99.94° | 20 (5 / 14 / 1) |
| E | Count / 1445 / 100 ms | 900 | 4153 | 89 / 2342 | 0.0365 m / 1.97° | 80 (42 / 28 / 10) |
| F | Time surface / 1470 / 200 ms | 1404 | 1632 | 27 / 954 | 0.362 m / 16.50° | 79 (17 / 15 / 47) |
| G | Count / 500 / 10 ms | 1003 | 3703 | 332 / 2170 | 0.0205 m / 0.885° | 199 (138 / 11 / 50) |

“HLoc raw matches” and “PnP candidates” are not interchangeable counts. HLoc combines matches from multiple references and can associate one query keypoint with multiple 3D points, so PnP candidates can exceed detected query features. The selected reference is the one with the most PnP-inlier track support in that HLoc cluster; the direct-pair count is specific to that reference, not the total over 293 references.

Case figures (each correspondence image includes the event image, selected RGB reference, keypoints, and a capped direct-match overlay; each pose image shows estimated and ground-truth axes in the corrected world frame):

- A: [correspondences](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_A_time_surface_1465_2000ms.png) · [poses](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_A_time_surface_1465_2000ms_pose.png)
- B: [correspondences](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_B_time_surface_515_2000ms.png) · [poses](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_B_time_surface_515_2000ms_pose.png)
- C: [correspondences](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_C_count_1630_1000ms.png) · [poses](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_C_count_1630_1000ms_pose.png)
- D: [correspondences](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_D_count_1650_200ms.png) · [poses](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_D_count_1650_200ms_pose.png)
- E: [correspondences](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_E_count_1445_100ms.png) · [poses](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_E_count_1445_100ms_pose.png)
- F: [correspondences](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_F_time_surface_1470_200ms.png) · [poses](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_F_time_surface_1470_200ms_pose.png)
- G: [correspondences](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_G_count_500_10ms.png) · [poses](../data/01_peanuts_light/wp4_visual_failure_analysis_v1/case_G_count_500_10ms_pose.png)

### Case A: many features, very little geometric support

The time-surface image at 2000 ms has dense, repeated streak-like edges and 1462 detected keypoints. Only 25 of 659 candidate query-to-3D correspondences are PnP inliers, and the inlier hull covers about `0.000078` of the image. In the selected reference, only eight direct tentative matches are present, of which three map to the saved inlier set and five to its outlier set. The visible inlier support is tightly localized. This is direct evidence that the feature count overstates useful, spatially distributed support in this case.

The image is consistent with temporal accumulation producing repeated edge structure, but the saved features do not retain event timestamps, so individual detections cannot be attributed to a particular moment or motion trail. The narrow inlier support is a strong explanation for weak pose constraints; it does not by itself prove why the 25 inlier correspondences were selected.

### Case B: broad inlier support, inaccurate pose

The prompt's inlier-count uncertainty is resolved: the saved log reports 769 PnP inliers among 2843 candidates, not 769 out of 769. The inlier hull covers about `0.597` of the query image. The selected reference (`frame_0000000590.png`) has 318 direct tentative matches: 298 map to PnP inlier pairs, none map to a PnP outlier pair, and 20 are not represented in the selected HLoc PnP candidate set. In the overlay, the inlier pairs span multiple visible regions and many appear associated with broad scene structures in both images. Thus the inaccurate pose is not explained by a complete lack of feature or spatial support.

The returned pose is nevertheless 0.854 m and 24.69° from event-camera ground truth. The 2 s time-surface image contains many repeated/extended edges. A single image assembled over a long interval can combine observations from different camera positions, while localization estimates one pose; temporal mixing is therefore a plausible failure mechanism. The visual overlay and RANSAC mask do not establish that every inlier is a physically correct correspondence, nor do they distinguish a coherent wrong-scene match from a temporally inconsistent image. A separate ground-truth correspondence audit would be required to make that claim.

### Case C: extreme count-image pose

The 1000 ms count image is nearly diffuse/washed out and produces only 59 detected features. HLoc forms 412 candidate query-to-3D associations and labels 43 as inliers; these counts include multiple 3D associations for some query keypoints. In the selected reference there are only eight direct matches: one maps to an inlier pair, six to outlier pairs, and one is absent from the selected PnP set. This supports weak and ambiguous image evidence despite the nonzero aggregate inlier count.

The raw saved pose is finite. Its quaternion norm is 1.0, the quaternion-derived rotation determinant is approximately +1, and the rotation orthogonality residual is near machine precision. The saved map-frame translation norm is approximately `3.907e15` map units. After the documented map Sim(3), the estimated event-camera center is approximately `[1.8565e15, -2.0621e13, -2.5375e13]` m, versus ground truth `[2.8435, 2.5844, 1.2754]` m. The estimated center is physically nonsensical, but the pose matrix is not NaN or a malformed rotation. The recorded error is therefore a finite catastrophic estimate, not an invalid-number artifact.

The corrected evaluator's saved-pose calculation was repeated for all seven cases; position and rotation errors match the saved CSV values within `1e-10` absolute/relative tolerance. The evaluator inverts HLoc's `T_event_map`, obtains the map-frame camera center, applies the same map-to-world Sim(3), and compares the resulting event-camera pose directly with interpolated event-camera ground truth. This makes a pose-convention or evaluation-transform mistake an unlikely explanation for Case C. The very large translation is consistent with a degenerate or severely ill-conditioned pose estimate from weak/ambiguous geometry, but this inspection cannot determine whether solver conditioning or incorrect correspondences is the primary cause.

### Additional comparisons

- **Case D (count, frame 1650, 200 ms):** 100 inliers sound substantial, but their image hull is only about `0.000596` of the image. The selected reference contributes five inlier, fourteen outlier, and one unclassified direct pair; the inlier support is clustered in a small region. The pose error is 825 m / 99.94°. This illustrates that inlier count alone hides spatial concentration.
- **Case E (count, frame 1445, 100 ms):** a successful longer-window comparison (0.0365 m / 1.97°). The visualization shows direct inlier and outlier matches and offers a useful same-sequence contrast with long-window failures.
- **Case F (time surface, frame 1470, 200 ms):** 1404 features but 27 inliers; unlike Case A, the saved inlier hull is broader (about `0.216`). Its 0.362 m / 16.50° error shows that feature quantity and even moderate hull coverage are not sufficient for accuracy. Many selected-reference direct matches do not occur in the selected PnP set.
- **Case G (count, frame 500, 10 ms):** successful baseline reference (0.0205 m / 0.885°) with 332 inliers and broad support. It provides a positive visual control for the same map and evaluation convention.

## Numerical checks

For all seven saved poses, the quaternion and translation parsed from `localization_results.txt` are finite. Quaternion norms are approximately 1, all derived rotation determinants are approximately +1, and rotation orthogonality residuals are on the order of `1e-15`. Recomputed pose errors match the saved per-query results. The map alignment scale used by the corrected evaluator is `0.4752308259` for these cases. No extreme value was clipped or discarded.

These checks validate the numerical form and evaluation path, not physical correctness. Case C is the clearest finite-but-catastrophic estimate. Cases A and D also have enormous finite translation estimates. For those, the image support patterns make poor geometry plausible, but correspondence identity and PnP conditioning were not independently proven.

## Outputs and limitations

`data/01_peanuts_light/wp4_visual_failure_analysis_v1/` contains seven combined image/correspondence visualizations, seven camera-pose visualizations, and `inspected_cases.csv` with match counts, PnP counts, errors, matrix checks, estimated/ground-truth centers, and visualization paths. Its `pose_numerical_status` field marks each pose `finite_valid_rotation`; none is a non-finite or malformed rotation. Large finite translations remain visible in the original errors and center values. `scripts/analysis/visualize_wp4_failures.py` reproduces these outputs from the saved artifacts and refuses to overwrite a non-empty output directory.

The original correspondence artifacts were available, so no targeted rerun was needed. The remaining limitations are:

- The displayed reference is the strongest inlier-support reference for each HLoc cluster, not every one of 293 references.
- PnP inlier status records agreement with the estimated pose under RANSAC; it does not certify that a correspondence is semantically correct.
- There are no per-feature event timestamps or independent ground-truth feature correspondences. This prevents attribution of each keypoint to motion timing and definitive verification of the visually plausible inliers.
- Visual correspondence assessment remains qualitative and is limited to the listed cases.

## Suggested cases for the CVPR report

Use Case B as the central diagnostic example: it sharply demonstrates that high inlier count and broad coverage can coexist with substantial pose error. Pair it with Case G as a successful 10 ms reference. Use Case A as a secondary figure or supplement to illustrate feature abundance with almost no distributed support. Case C is valuable in a numerical-failure appendix or supplement, with its finite-but-astronomical pose clearly labeled; its extreme value should not be presented as a typical error. Cases D, E, and F are useful supporting examples but are less necessary in the main report.

## Reproduction

From the project root:

```bash
conda activate vamr-project
python scripts/analysis/visualize_wp4_failures.py
```

This reads the existing WP4 features, matches, localization logs, poses, map, and images. It does not invoke event-image generation, feature extraction, LightGlue, or localization.
