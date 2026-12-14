# WP4 failure analysis

## Scope and data sources

This report analyzes the completed `data/01_peanuts_light/wp4_window_duration_sweep_gpu_v1/` experiment. It reads the merged `results/per_query_results.csv` (396 rows) and the experiment definition in `docs/WP4_WINDOW_DURATION_SWEEP.md`. No image generation, feature extraction, matching, or localization was run for this analysis. The source experiment files were left unchanged.

The source table joins each generated-image record to its matching/localization record by frame. `query_name` retains the source query filename, `query_timestamp` is the original integer timestamp in microseconds, and `event_count` is the number of events in the selected interval. `matching_count` is the saved `raw_reference_matches` count: the aggregate raw query-to-reference feature correspondences from exhaustive matching, not a count of unique query keypoints or verified inliers. `spatial_coverage` is the existing inlier convex-hull fraction (`inlier_hull_fraction`), i.e. hull area divided by image area. Pose errors and all other values retain the original units and definitions.

The experiment covers count images and time surfaces at 5, 10, 20, 50, 100, 200, 500, 1000, and 2000 ms for the same 22 held-out queries. Therefore each table row corresponds to one planned query/representation/duration combination.

## Definitions

A query succeeds only when both original thresholds pass: position error `<= 0.10 m` and rotation error `<= 5 degrees`. A query fails if either error exceeds its threshold. Failure categories are assigned in this order:

- `pipeline_failure`: image/representation generation, feature extraction, or matching did not succeed.
- `no_pose`: pipeline stages succeeded but no pose was returned (also used if a returned-pose error is absent in the saved record).
- `success`: both thresholds pass.
- `position_only`: position exceeds 0.10 m while rotation is at most 5 degrees.
- `rotation_only`: rotation exceeds 5 degrees while position is at most 0.10 m.
- `both`: both thresholds are exceeded.

For the cross-duration best combined error, only records with returned-pose position and rotation errors are considered. The score is `E = position_error_m / 0.10 + rotation_error_deg / 5.0`; lower is better. Best-error durations are reported separately from the longest duration that succeeds. The first failure after success is the earliest failed duration in ascending order after any earlier successful duration; success is not assumed monotonic.

Aggregate medians of feature count, inliers, spatial coverage, and event count use all 22 planned queries. Pose-error medians use returned poses only, consistent with the WP4 report. This completed run returned a pose for all 396 records.

## Output files

- `results/per_query_compact.csv`: 396 rows with the requested per-query diagnostic fields and category.
- `results/failures_only.csv`: all 223 threshold failures, retaining extreme pose errors. Rows are ordered by representation, duration, then descending position error.
- `results/query_duration_summary.csv`: 44 rows, one per representation/query, with successful-duration count, shortest/longest successful duration, first failure after a prior success, and best position, rotation, and combined-error durations and values.
- `results/failure_summary.csv`: 18 rows, one per representation/duration, with planned/success/failure counts, position-only/rotation-only/both counts, and requested medians.
- `figures/failure_count_by_duration.png`: failure count against logarithmic duration.
- `figures/query_success_by_duration.png`: success/failure matrix, one row per query in each representation panel.
- `figures/features_vs_spatial_coverage.png`: detected features against inlier hull coverage, grouped by success and representation.
- `figures/position_error_by_duration.png` and `figures/rotation_error_by_duration.png`: individual query errors across duration, with logarithmic duration and error axes.

## Aggregate findings

| Duration | Count successes | Count failures | Time-surface successes | Time-surface failures |
|---:|---:|---:|---:|---:|
| 5 ms | 22 | 0 | 21 | 1 |
| 10 ms | 22 | 0 | 20 | 2 |
| 20 ms | 17 | 5 | 19 | 3 |
| 50 ms | 7 | 15 | 18 | 4 |
| 100 ms | 5 | 17 | 14 | 8 |
| 200 ms | 1 | 21 | 7 | 15 |
| 500 ms | 0 | 22 | 0 | 22 |
| 1000 ms | 0 | 22 | 0 | 22 |
| 2000 ms | 0 | 22 | 0 | 22 |

There were no saved generation, feature-extraction, matching, or no-pose failures. Thus all 223 failures are returned-pose threshold failures; category counts split them into position-only, rotation-only, and both in `failure_summary.csv`.

Count localization loses success more quickly in the middle durations in this sequence: it has 7/22 successes at 50 ms versus 18/22 for time surfaces, and 5/22 versus 14/22 at 100 ms. At 20 ms, the pattern is mixed (17 count successes, 19 time-surface successes). At 200 ms count has one success and time surface has seven. Both representations have no successes at 500 ms or longer. These are observations on this sequence and query set, not general performance claims.

The results are not monotonic per query. For count, only one query succeeds at 200 ms (`frame_0000000530.png`); its first subsequent failure is at 500 ms. Several queries first fail at 20 ms, while others remain successful through 50, 100, or 200 ms. For time surface, seven queries remain successful through 200 ms and all first fail at 500 ms; the other queries have earlier first failures. The summary CSV distinguishes these success limits from the lowest-error durations.

## Cross-duration and diagnostic observations

- At 20 ms, the five count failures and three time-surface failures are disjoint. At 50 ms, three failures overlap, twelve are count-only, and one is time-surface-only. At 100 ms, all eight time-surface failures are also count failures, with nine additional count failures. This indicates representation-dependent behavior for some queries at shorter/middle durations, and a shared difficult subset at 100 ms.
- Time surfaces often retain many detected features at long windows while having very few inliers. For example, `frame_0000001465.png` at 2000 ms has 1,462 features but 25 inliers, near-zero hull coverage (`0.000078`), and errors of about 5004.5 m and 131.5 degrees. `frame_0000001470.png` at 200 ms has 1,404 features and 27 inliers, despite a less restricted hull fraction (`0.216`); its errors are 0.362 m and 16.5 degrees.
- Many inliers and broad coverage also do not ensure an accurate pose. Time-surface `frame_0000000515.png` at 2000 ms has 769 inliers and 0.597 hull coverage, but position error is 0.854 m and rotation error 24.7 degrees. `frame_0000000525.png` at 1000 ms has 727 inliers and 0.495 coverage but errors of 0.432 m and 13.3 degrees.
- Count `frame_0000001650.png` at 200 ms is another case with 100 inliers but extremely poor pose (825 m, 99.9 degrees) and hull coverage below 0.001. This is consistent with inadequate spatial support in that particular case, but the error alone does not identify why the inliers formed that geometry.
- Spatial coverage and inlier count are useful diagnostics but do not alone establish correctness. Broad coverage with high inlier counts can still accompany large errors, while narrow coverage often co-occurs with poor pose. The saved CSV cannot show whether apparent inlier correspondences are semantically/geometrically correct beyond the original estimator's inlier test.
- The most extreme errors are concentrated in long-window records, especially 1000–2000 ms. Count position errors at 1000 ms include values around `1.86e15 m` for frame 1630 and `1.59e15 m` for frame 1625; these are preserved as recorded, not clipped. Time-surface extreme cases include frame 1465 at 2000 ms (about 5004.5 m) and frame 1645 at 1000 ms (about 2231.5 m). Several of the most extreme count records occur around timestamps for frames 1615–1635; the time-surface extremes include frames 1445–1470 and 1645. The mapping from frame identifiers to timestamps is retained in the compact table.

## Queries for manual inspection

The following are informative examples for inspecting saved event images, reference matches, inlier geometry, and pose estimates:

- `frame_0000001465.png`: time-surface features remain numerous at 2000 ms but only 25 PnP inliers remain, hull coverage is nearly zero, and the pose error is extreme.
- `frame_0000000515.png`: time surface at 2000 ms has 769 inliers and broad coverage but still misses both accuracy thresholds, a useful case for checking whether plausible support produces a wrong pose.
- `frame_0000001630.png` and `frame_0000001625.png`: count-image position-error extremes at 1000 ms; both have very low detected feature counts and zero inlier hull coverage.
- `frame_0000001650.png`: count image at 200 ms has 100 inliers but very poor pose accuracy with extremely limited hull coverage.
- `frame_0000000530.png`: unusually tolerant count query, succeeding through 200 ms while its time-surface counterpart remains successful through 200 ms as well; inspect alongside its first later failure.
- `frame_0000001445.png`: count retains success through 100 ms while time surface succeeds through 200 ms, providing a useful direct representation comparison.

These examples were selected to represent different diagnostics, not as an exhaustive explanation of the failures.

## Limitations

This is one sequence and 22 held-out queries. The diagnostics are associations among recorded feature counts, raw match counts, PnP inliers, inlier hull area, and pose errors. They do not establish causality. A low inlier count does not prove matching caused the failure, and high inlier count or broad coverage does not prove correspondences are correct. No new matching visualization or correspondence audit was generated. The source has no separate post-match “successful unique match” field, so `matching_count` uses `raw_reference_matches` and should not be interpreted as unique verified correspondences. Pipeline/no-pose branches are implemented in the classifier but are absent from this completed dataset.

## Reproduction

From the repository root, with the `vamr-project` environment active (Matplotlib and NumPy required):

```bash
conda activate vamr-project
python scripts/analysis/analyze_wp4_failures.py \
  --root data/01_peanuts_light/wp4_window_duration_sweep_gpu_v1 \
  --output data/01_peanuts_light/wp4_failure_analysis_v1
```

The script refuses to overwrite a non-empty output directory and only reads the completed sweep's merged per-query CSV.
