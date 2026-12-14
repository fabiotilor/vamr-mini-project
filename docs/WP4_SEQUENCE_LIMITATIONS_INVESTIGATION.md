# WP4 sequence limitations investigation: `10_office` and `15_apartment_day`

**Date:** 2026-12-14
**Scope:** Read-only analysis of extracted sequence data and the existing `final_hybrid_evaluation_00_15_run4` outputs. No mapping, localization, or full evaluation was rerun. No dataset, configuration, source, or existing result was changed.

## Executive conclusion

**Neither sequence currently supports the proposed causal WP4 case study as a quantitative result.** `10_office` has rapid viewpoint change, but its initial motion is not unusually fast relative to its own later motion, the event stream covers only the first second, and the RGB-to-reference-map pose alignment fails. The saved queries all returned PnP poses, so there is no demonstrated motion-caused localization failure. `15_apartment_day` has measurable frame-brightness variation, but it is confounded by changing viewpoint/content and no exposure/gain series was analyzed. Its AprilTag-derived pose convention cannot be established from the available message metadata; inverse-pose fitting improves but does not pass the alignment gate. Its localization outputs likewise cannot be judged for absolute accuracy.

Retain both in the dataset and main suite with their existing results marked **pose accuracy unavailable**. Do not present either as a quantitative speed/illumination comparison. `10_office` can support a qualified qualitative discussion of short event coverage and difficult early reference geometry. `15_apartment_day` can support a qualified illustration of changing image appearance, but should not be called an illumination-caused localization failure. Establishing causality needs verified pose provenance/alignment plus controlled or matched-condition comparisons.

## Findings: `10_office`

### Motion and event coverage

Finite differences were computed from `sequences/10_office/stamped_groundtruth.txt`, using timestamp deltas and quaternion relative rotations. The full trajectory has a 46.669 s tracking gap; the derivative across that interval is not a physical velocity. For the summary below, only adjacent samples with `dt < 2 × median(dt)` were used (2,413 intervals; median sample spacing 6.60 ms). The gap and the largest derivatives remain disclosed here rather than silently treated as ordinary motion.

| Interval | Translation speed, median / P95 | Angular speed, median / P95 |
|---|---:|---:|
| Entire sequence, short intervals | 0.98 / 1.29 m/s | 37.9 / 110.8°/s |
| First 1 s | 1.18 / 1.26 m/s | 47.2 / 73.2°/s |
| 1–12 s, first tracked period | 0.99 / 1.25 m/s | 35.6 / 87.0°/s |
| 59–67 s, second tracked period | 0.84 / 1.59 m/s | 39.6 / 438.9°/s |

The first second has somewhat higher median translation than the sequence median, but its P95 translation and angular speed are below the remainder/second-period tails. This does **not** support unusually fast initial motion as the cause of the alignment discrepancy. Very large raw maxima (16.3 m/s and 4,608°/s) occur among sparse/irregular intervals and should not be interpreted as representative continuous camera speed.

The HDF5 event interval is exactly about 1.0 s and overlaps the initial motion only. Integrity validation finds 4,492,550 events, 50 complete 10 ms query windows, and 13,075 / 33,324 / 89,330 minimum / median / maximum events per joint query window. The existing WP2 queries are frames 1–49, so they do cover this event interval and the problematic early GT portion. Event generation is present and nontrivial; this does not establish event quality or cross-modal match quality by itself.

### Image quality, map, and localization

Sampled grayscale images (every 20th frame) have global mean brightness median 86.5/255 (P5–P95 43.1–108.6) and median Laplacian variance 125.4. These whole-image metrics vary strongly with changing scene content and are not a motion-blur measurement. No exposure/gain record was joined to frames and no calibrated blur/shutter analysis was performed. Existing contact-sheet notes describe a large view change over frames 0–100. This supports rapid viewpoint change, not visible blur or rolling-shutter failure.

The existing map is not obviously a poor reconstruction by its internal metrics: 168/168 references registered, 4,553 3D points, 48,096 observations, and 1.43 px median / 2.26 px P95 point reprojection error. Nevertheless, reference-only Sim(3) alignment to the released pose assumption fails its configured gate: 0.936 m position P95 and 16.13° rotation P95 (medians 0.152 m and 3.42°). Saved query logs show 22/22 queries returned local poses for each of RGB, count, time-surface, and E2VID methods. Thus no RANSAC/localization return failures are recorded. PnP inliers are diagnostics only; absolute errors are withheld because the reference alignment is invalid.

The discrepancy is therefore demonstrably an evaluation/reference-pose consistency problem. Its concentration at the beginning, described in the supplied investigation context, is consistent with an initialization/tracking or pose-correspondence issue, but current data do not identify which. The event stream does cover that initial interval, so lack of event overlap is not the explanation for these particular queries. There is no defensible evidence that fast motion itself caused cross-modal matching or localization failure.

## Findings: `15_apartment_day`

### Pose provenance and convention

The extracted archive has 3,838 RGB frames, 224,965,515 events, 613 released GT samples, and 3,808 complete 10 ms joint GT/event windows. Project inspection records the GT samples as matching `/apriltags/single_marker_pose`; the ROS bag has no `/tf`, `/tf_static`, or separate mocap pose topic, and those pose messages have empty `frame_id`. The local calibration gives an RGB/event baseline of about 1.56° and 4.46 mm, too small to explain a 130° reference rotation residual.

The EDS supplement says `15_apartment_day` uses an AprilTag for start/finish positions and describes released GT as camera-frame poses with the marker-to-camera transform applied ([EDS CVPR supplement, §4](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Hidalgo-Carrio_Event-Aided_Direct_Sparse_CVPR_2022_supplemental.pdf#page=11); [official EDS dataset page](https://rpg.ifi.uzh.ch/eds.html)). This establishes generic dataset provenance, but not which exact transform direction/frame the released topic carries for this sequence. With no frame IDs or inspected publisher/export source, the claim “marker in camera” versus “camera in marker” remains **unestablished**. The bag being present does not alone resolve it; ROS bag metadata could not be queried through an installed `rosbag` package in the existing environment.

Direct RGB-assumption reference alignment has 0.575 m position P95 and 130.44° rotation P95. The inverse-pose diagnostic improves this to 0.438 m and 23.24°, still far outside the 0.20 m / 10° gate. It suggests a convention hypothesis, not proof of the correct transform. The reported `T_1_0` calibration is far too small to account for the discrepancy. Absolute pose accuracy is unavailable for all 22 planned queries and all four representations.

### Illumination, event activity, and localization

Sampling every 20th RGB frame gives grayscale global mean brightness median 117.6/255, P5–P95 85.8–143.6, and sampled range 79.5–156.8. Sampled image standard deviation ranges 21.6–78.0. The variation is measurable and visually compatible with changed illumination, but global averages also change with viewpoint, visible surfaces, and shadows. These summaries do not isolate illumination from scene composition. Median Laplacian variance is 63.7; this is not directly comparable to office because image texture and scene differ. No exposure/gain trend or fixed-region illumination measurement was available in the analysis.

Event activity is substantial across the full 77.0 s stream (2.92 million events/s overall); the validated median is 23,169 events per joint 10 ms window (minimum 92, maximum 130,861). This demonstrates varying event counts, not that illumination transitions caused those changes: motion also drives events. The 22 saved RGB query frames span brightness values 87.5–153.3. Their PnP poses all returned, with median inliers 50.5 for RGB and 57–63 across event methods. Query-level brightness and PnP inliers have weak-to-moderate positive descriptive correlations (r≈0.38–0.47 across methods, n=22); given viewpoint/content confounding and invalid GT, this is not evidence that brighter illumination improves localization. There is no per-query verified-match failure or absolute-error trend demonstrating illumination-related localization failure.

The map has 124 registered references, 1,289 3D points, and 0.91 px median / 1.91 px P95 reprojection error. Internal map fit is reasonable, but sparse coverage and failed GT alignment prevent interpreting absolute pose quality. Existing diagnostics support a pose-convention/correspondence problem as the immediate evaluation limitation; illumination remains a plausible domain factor but untested causally.

## Comparison and evidence table

| Finding | Status | Evidence / path |
|---|---|---|
| Office initial camera motion is unusually fast | **Not supported** | GT finite differences above; first-second P95 1.26 m/s and 73.2°/s vs full short-interval P95 1.29 m/s and 110.8°/s. `sequences/10_office/stamped_groundtruth.txt` |
| Office has a large early viewpoint change | **Strongly supported** | Existing contact-sheet observations; query frames 1–49 cover the initial interval. `runs/10_office/hybrid_auto_v1/query_selection.csv` |
| Office event data cover the problematic initial motion | **Confirmed by existing data** | Event time range 1.0 s; 50 complete joint windows; 4.49M events. `runs/10_office/integrity_v1/sequence_integrity_report.json` |
| Office has demonstrated motion-caused localization failures | **Not supported** | 22/22 query PnP returns per representation; pose accuracy blocked by alignment. `final_hybrid_evaluation_00_15_run4/runs/10_office/hybrid_auto_v1/localization/*/localization_per_query.csv`; `absolute_pose_evaluation_v1/method_summary.csv` |
| Office initial RGB blur/exposure/rolling shutter explains pose discrepancy | **Unable to determine** | No exposure/gain/shutter analysis; global sharpness proxy confounded by content. Extracted images under `sequences/10_office/images/` |
| Office reference map internally reconstructs | **Confirmed by existing data** | 168 registered images; 4,553 points; median/P95 reprojection 1.43/2.26 px. `.../10_office/hybrid_auto_v1/map/map_statistics.json` |
| Office released-pose/reference alignment is valid | **Not supported** | 0.936 m / 16.13° P95; gate limits 0.20 m / 10°. `.../10_office/hybrid_auto_v1/frame_alignment_hypotheses.json`, `ground_truth_accuracy_status.json` |
| Apartment global frame brightness varies substantially | **Confirmed by existing data** | Sampled mean range 79.5–156.8/255; P5–P95 85.8–143.6. Extracted images under `sequences/15_apartment_day/images/` |
| Apartment brightness variation is specifically illumination change | **Plausible but unverified** | Image appearance and brightness vary, but viewpoint/content/shadows confound global metrics; no exposure series or fixed-region analysis. |
| Apartment GT pose convention is established as marker-in-camera or camera-in-marker | **Unable to determine** | Topic has empty `frame_id`; no TF or publisher/export definition. Generic supplement wording only; ROS bag `/media/fabio/DATA/VAMR-mini-project/source_archives/15_apartment_day_dual_setup_with_apriltags.0.bag` |
| Apartment inverse pose fixes the GT convention/alignment | **Not supported** | Residual improves but remains 0.438 m / 23.24° P95, above gates. `.../15_apartment_day/hybrid_auto_v1/frame_alignment_hypotheses.json` and pose evaluation outputs |
| Apartment localization failures correlate causally with illumination | **Not supported** | All selected PnP poses return; n=22 descriptive correlations are confounded, and absolute GT errors unavailable. `.../15_apartment_day/hybrid_auto_v1/localization/*/localization_per_query.csv` |
| Apartment map internally reconstructs | **Confirmed by existing data** | 124 registered images; 1,289 points; median/P95 reprojection 0.91/1.91 px. `.../15_apartment_day/hybrid_auto_v1/map/map_statistics.json` |

Across these saved maps, apartment has fewer map points and fewer median RGB PnP inliers (50.5 vs 166.5), but the sequences differ in scene texture, query view, and map coverage. This comparison cannot attribute the difference to illumination or motion. Event window counts also differ and are not normalized for scene motion or sensor response.

## WP4 recommendations

1. **Main quantitative evaluation:** Keep both sequences in the dataset/suite for completeness, but label their absolute pose metrics unavailable and do not include them in aggregate accuracy denominators until GT/reference alignment and provenance are resolved. Their already completed PnP-return/matching diagnostics can be reported separately from pose accuracy.
2. **Qualitative analysis:** `10_office` is suitable for a caveated example of abrupt viewpoint change, early reference-pair weakness, and event coverage restricted to the first second. It is not currently evidence that high speed causes failure. `15_apartment_day` can illustrate changing appearance and AprilTag GT provenance uncertainty, but not illumination-caused localization degradation.
3. **Causal experiment for office:** First validate GT pose conventions/timestamps against the references using independently verified poses. Then compare query localization across speed bins with matched viewpoint, event-window support, and map coverage; include blur/exposure diagnostics and per-query match→verification→PnP counts. Ensure queries cover more than the first second if claiming sequence-wide motion effects.
4. **Causal experiment for apartment:** Recover the AprilTag publisher/export convention and validate its pose against known tag geometry or another independent pose source. Then measure fixed-region luminance/exposure and event counts while controlling for camera motion/viewpoint, and compare localization under matched geometry across illumination conditions.
5. **No exclusion is warranted from this investigation.** The evidence says “retain with caveat and investigate further,” not that either sequence is corrupt. Do not silently discard alignment outliers or change evaluation gates.

## Reproducible diagnostics

Read-only source data and results:

```text
/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences/{10_office,15_apartment_day}/stamped_groundtruth.txt
/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/{10_office,15_apartment_day}/integrity_v1/sequence_integrity_report.json
/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run4/runs/{10_office,15_apartment_day}/hybrid_auto_v1/
```

Diagnostics used: NumPy/SciPy timestamped finite differences (`||p[i+1]-p[i]||/dt`, quaternion relative rotation angle `/dt`); OpenCV grayscale mean/std and Laplacian variance on every 20th image; CSV summaries of saved `localization_per_query.csv`; JSON inspection of map and alignment summaries. The dataset integrity reports supplied event counts and joint-window coverage. No evaluation runner was called. The bag was not decoded because `rosbag` is unavailable in the existing Python environment; no packages were installed.
