# Run5 metrics and denominator rules

Source: DATA run5 root, pooled summary dated `20261218_100338`; copied files in `run5/`. Query exports: `plot_data/run5_per_query.csv` contains the 1,408 pose/error/evaluation records; `plot_data/run5_localization_diagnostics.csv` contains 1,408 rows of matching and PnP diagnostics.

## Dataset-level results

| Method | Valid GT | Returned | Joint successes | Success rate | Translation median / P95 (m) | Rotation median / P95 (deg) | Runtime median / P95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| WP1_RGB | 256 | 256 | 254 | 99.22% | .0117 / .0353 | .505 / 1.216 | .993 / 1.387 |
| WP2_E2VID | 256 | 256 | 241 | 94.14% | .0207 / .1133 | .543 / 1.345 | 10.116 / 10.639 |
| WP2_count | 256 | 255 | 182 | 71.09% | .0320 / 4.8023 | .776 / 128.143 | 1.159 / 1.643 |
| WP2_time_surface | 256 | 256 | 168 | 65.63% | .0379 / 8.8663 | .898 / 141.629 | 1.163 / 1.607 |

Threshold: translation error ≤0.10 m AND rotation error ≤5°. The joint success denominator is all rows with valid ground truth, so a valid-GT row with no returned pose is a failure. Translation and rotation percentiles use valid-GT rows with returned poses and finite errors. Runtime percentiles use every row with runtime recorded (308 per method in the summary); runtime includes feature, matching, localization and diagnostic stages plus representation generation where applicable according to evaluator aggregation. It is not end-to-end map-build time. Dataset totals pool query rows, not average sequence rates. Missing/rejected GT is excluded from success and error denominators.

## Ground-truth coverage

There are 352 planned queries per method (16 × 22). Full 22-query coverage: 00–03, 06–09, 11, 13, 14 (11 sequences; 242 queries). Partial: 04 has 4, 05 has 5, 12 has 5 (14 queries). Alignment unavailable: 10_office and 15_apartment_day, 0 valid poses. Total valid GT = 256. This agrees with the prompt's stipulated coverage. Never count the 96 unavailable rows as failures.

## Per-sequence result overview

The complete machine-readable table `run5/per_sequence_summary.csv` has all counts and error/runtime quantiles. Salient results:

- RGB succeeds on 254/256; its two failures occur in otherwise valid sequences.
- E2VID succeeds on 241/256. On sequence 13, all 22 poses are returned, yet only 13 meet both thresholds; median translation error is 8.67 cm, P95 15.56 cm, while rotation median/P95 are 0.405°/0.865°. This is predominantly translational error under the chosen threshold, not localization abstention.
- Count succeeds on 182/256 and returns 255/256; time surface succeeds on 168/256 and returns all 256. Their very large P95 errors indicate gross wrong poses, despite high pose-return rates.
- Sequence 05 is sparse and partial: E2VID 5/5, RGB 5/5, count 1/5 among 4 returned, time surface 0/5.
- Sequence 13 event modalities are markedly weaker than RGB: E2VID 13/22, count 8/22, time surface 6/22; RGB 22/22.
- Partial sequences are descriptive only; denominators 4 or 5 give high uncertainty.

Failure attribution must not be asserted from summary metrics alone. Correlate per-query diagnostics (feature_count, raw matches, 3D cluster correspondences, PnP candidates/inliers, inlier spatial coverage, failure_reason) with errors. Returned poses can be grossly wrong; counts alone do not diagnose cause.
