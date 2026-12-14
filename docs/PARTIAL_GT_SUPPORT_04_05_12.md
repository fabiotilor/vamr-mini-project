# Partial GT-supported evaluations: `04_floor_loop`, `05_rpg_building`, `12_floor_eight_loop`

**Date:** 2026-12-14. This is a read-only investigation of extracted inputs and existing `final_hybrid_evaluation_00_15_run4` results. The evaluation protocol and fixed 22-query selections were not changed. No mapping or localization was rerun.

## Executive conclusion

The 4/22, 5/22, and 5/22 GT-supported counts are confirmed. All 22 selected queries in each sequence have complete 10 ms event windows; every one was localized by all four representations; and reference-only Sim(3) alignment passes the existing 0.20 m / 10° gate in all three. The partial accuracy denominators are caused by **sparse/interrupted released GT plus a uniform temporal query schedule**. The evaluator correctly rejects queries that lie inside long GT gaps; it does not indicate event-coverage or localization failure.

The current protocol can support more GT-valid query timestamps because there are thousands of eligible RGB frames with complete event windows in GT-covered segments. However, the evaluator-produced 22-query results cannot be retroactively expanded without choosing and localizing additional query frames, so this report does not claim extra measured accuracy. More valid queries can be added in a separate, predeclared extension using only these supported frames, the same 10 ms windows, unchanged interpolation and alignment gates, and a disclosed selection rule. Frames in GT gaps must remain excluded. Coverage in 04’s terminal GT runs is not map-supported by registered references, so it is a poor candidate region pending mapping/reference investigation.

## Coverage comparison

| Sequence | RGB frames | GT samples | GT segments¹ | Interpolatable RGB | RGB span covered | Events | Complete event windows | Joint GT + event RGB | Planned / GT-valid queries | Localized (any rep.) | Accuracy-evaluable (any rep.) | Registered refs | Alignment P95 pos / rot | Map points | Reproj median / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `04_floor_loop` | 8,550 | 2,525 | 33 | 1,316 | 15.4% | 946,414,253 | 8,547 | 1,314 | 22 / 4 | 22 | 4 | 194/261 | 7.31 cm / 4.04° | 4,805 | 1.27 / 2.14 px |
| `05_rpg_building` | 11,293 | 5,919 | 31 | 2,011 | 17.8% | 425,050,678 | 11,273 | 1,992 | 22 / 5 | 22 | 5 | 403/403 | 2.67 cm / 4.27° | 6,199 | 1.43 / 2.16 px |
| `12_floor_eight_loop` | 10,879 | 5,571 | 5 | 1,894 | 17.4% | 1,123,507,336 | 10,877 | 1,892 | 22 / 5 | 22 | 5 | 379/379 | 2.55 cm / 4.22° | 6,008 | 1.44 / 2.16 px |

¹ Segment = maximal consecutive GT samples whose bracketing intervals do not exceed the implementation’s allowed gap. For the exact segments, counts, durations, median within-segment sample intervals, largest internal interval, RGB coverage, and registered references, see `gt_segments.csv`. Short segments include detections; their segmentation does not assert tracking failure. Official EDS documentation says these long sequences provide ground truth at the start and end locations, which supports the interpretation of deliberately sparse coverage, but does not explain every internal discontinuity ([EDS CVPR supplement, §4](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Hidalgo-Carrio_Event-Aided_Direct_Sparse_CVPR_2022_supplemental.pdf#page=11)).

The GT sample cadence within dense portions is about 6.6 ms. The maximum valid interpolation intervals are 19,803 µs (04/05) and 19,800 µs (12), calculated as `ceil(3 × median GT sample interval)`. The largest observed intervals are 95.014 s, 185.169 s, and 181.632 s. There is no interpolation or extrapolation across these gaps. Although the total GT timestamp range spans most of each RGB sequence, only 15–18% of individual RGB frames are supported under the maximum-gap rule. This distinction matters: timestamp-range containment alone does not mean valid GT.

All three event streams cover virtually the full RGB time range. Event coverage removes only 2–21 RGB frames from otherwise GT-supported frames. Thus events are not the bottleneck for the original query schedule.

## Why each fixed evaluation is partial

### `04_floor_loop`: 4/22

The planned queries at frames 1, 408, and 814 fall in the first two GT segments; frame 8546 falls in the final GT segment. The other 18 are in the long unsupported interval, where the nearest bracketing GT samples are 95,013,621 µs apart versus a 19,803 µs limit. All 22 windows are complete and all localize. Alignment uses 194 valid registered references and passes at 7.31 cm / 4.04° P95. Map construction registered 194 of 261 selected references, with 4,805 points and 1.27 / 2.14 px median/P95 reprojection error.

The two large early GT segments (elapsed 0–4.462 s and 4.554–12.632 s) have 67 and 121 registered references, respectively. They contain 335 and 605 GT/event-supported RGB frames before removing references and planned queries. The terminal segments near elapsed 110.2–111.6 s and 112.35–114.03 s have 107 and 125 supported RGB frames, but **zero registered map references**. The latter observations could provide a pose target but currently lack segment-local reference map support; adding them is not a safe way to increase the current evaluation denominator without understanding map coverage.

### `05_rpg_building`: 5/22

Valid planned queries are frames 1, 537, 10199, 10737, and 11273. The other 17 lie in the large GT gap (185,169,378 µs versus 19,803 µs allowed). Event windows and localization all succeed for all 22. All 403 selected references register, and 403 valid reference poses provide alignment; P95 alignment is 2.67 cm / 4.27°. Map quality is internally consistent (6,199 points, 1.43 / 2.16 px reprojection median/P95).

GT-supported runs are distributed at the beginning and end. The later substantial segments at elapsed 200.739–212.276 s, 212.303–219.760 s, and 222.321–228.380 s contain 571, 369, and 300 supported RGB frames and have 114, 74, and 60 registered references. Additional query times can therefore be drawn from existing GT/event/map-supported portions without crossing a gap.

### `12_floor_eight_loop`: 5/22

Valid planned queries are frames 1, 518, 9841, 10359, and 10877. The other 17 lie in a 181,632,052 µs GT gap versus a 19,800 µs limit. All windows are complete and every query localizes. All 379 selected references register, providing valid alignment references; P95 is 2.55 cm / 4.22°. The map has 6,008 points and 1.44 / 2.16 px median/P95 reprojection error.

GT segments cover elapsed 0–13.94 s (four adjacent supported segments, with a brief 39 ms break) and 195.571–220.011 s. The long terminal segment contains 1,208 GT/event-supported RGB frames and 241 registered references. Additional valid query times are available in both broad supported portions.

## Query-level audit

The complete audit is `planned_query_audit.csv` (66 rows). It provides, for every planned query:

- exact RGB frame and integer/decimal timestamp;
- GT interpolation availability and the canonical failure reason;
- complete-window status and exact window limits;
- GT segment ID when supported;
- reference-list membership;
- reference-only alignment gate status and P95 values;
- for each of RGB, count, time-surface, and E2VID: saved result presence, pose return, accuracy eligibility, errors/success where present, and localization failure reason;
- exact denominator exclusion reason.

All planned queries are absent from the reference list, as intended. Every query has a localization output and `localization_returned=True` in each method. The four alignment diagnostics are based on reference cameras only. For each sequence, all GT-valid planned queries have accuracy metrics in the saved per-query evaluation; all other selected queries carry the explicit `timestamp inside ground-truth gap` rejection. There are zero queries excluded for incomplete event windows, alignment failure, or localization failure. The reported query numbers are across-query counts; the per-method summaries report the same valid count for all four methods.

## Recovery assessment

| Sequence | Classification | Evidence and limit |
|---|---|---|
| `04_floor_loop` | **Potentially recoverable, pending reference-map investigation** | 1,314 frames are GT/event-supported and unplanned/non-reference candidates exist in early segments with 67 and 121 registered references. Candidate times can raise the number of supported query observations, but localization must be run for them to obtain estimates. The terminal GT segments have no registered references; do not treat their candidate frames as recoverable under the current map without addressing that coverage. |
| `05_rpg_building` | **Recoverable without protocol changes** | Thousands of GT/event-supported frames are not planned/reference frames. Later supported segments have 60–114 registered references and 403 total map references. Extra queries can be selected under a disclosed rule, then localized and evaluated with the unchanged protocol. |
| `12_floor_eight_loop` | **Recoverable without protocol changes** | Thousands of eligible frames are available, including a long end segment with 241 references and early segments with 20–95 references. Extra queries can be selected and processed without changing support rules. |

`recovery_candidate_examples.csv` lists exact illustrative timestamps (up to eight evenly spaced candidates per GT segment), marks whether each is a reference (all examples are not), confirms GT/event support, and records the count of registered references in that segment. It does not claim that those frames were localized or that they will localize successfully. Query spacing, number of added queries, and selection criteria should be fixed before running any extension to avoid outcome-driven selection. A uniform-in-time schedule is the reason the current queries miss long GT-supported periods; support-aware selection is legitimate if explicitly reported as a separate protocol extension and uses no pose extrapolation or changed thresholds.

## Alignment and mapping diagnosis

All three have enough valid reference poses for a reference-only fit, and all pass the configured alignment thresholds. Residuals are small and not a gate failure: 04 median/P95 position 3.35/7.31 cm and rotation 2.53/4.04°; 05 0.97/2.67 cm and 2.34/4.27°; 12 1.19/2.55 cm and 2.23/4.22°. The map has registered references in the GT-supported start/end portions of 05 and 12, and the two major early portions of 04. Alignment is therefore not the cause of the partial denominator. This does not certify the unresolved released sensor-frame provenance noted by the project: alignment is under the disclosed provisional `rgb_cam0` assumption.

The map’s internal reprojection values are not a substitute for spatial coverage. In particular, 04’s ending GT segments currently have no registered references despite good global map reprojection statistics. That is a local map-coverage limitation distinct from GT interpolation validity.

## Recommendations

1. Report the existing fixed-suite results as **4/22, 5/22, and 5/22 accuracy-evaluable queries**, with pose-return rate separately reported as 22/22 for all methods. Name the valid-GT denominator; do not present it as localization recall over all 22.
2. Keep the existing protocol and thresholds. Do not include the 18/17/17 gap queries in accuracy, infer their GT, or use the maximum-gap rule to bridge the long intervals.
3. A follow-up evaluation may add queries from `recovery_candidate_examples.csv` or another predeclared eligible-frame selection. It must regenerate/localize those query images under the same map/method settings; only then can it claim increased evaluated counts. Preserve the original 22-query results and report the extension distinctly.
4. Prioritize 05 and 12 for straightforward support-aware query extensions. For 04, first limit added quantitative candidates to the early mapped GT segments; inspect why none of the terminal selected references registered before using terminal GT.
5. State that the evaluable subset is nonuniform in time and may not represent full-sequence performance. The current schedule has three/four supported queries at the sequence ends and many gap queries, so aggregate accuracy is a conditional metric on GT-supported timestamps.

## Source files and diagnostic procedure

- Inputs: `sequences/<sequence>/stamped_groundtruth.txt`, `images/timestamps.txt`, `events.h5`.
- Existing integrity: `runs/<sequence>/integrity_v1/sequence_integrity_report.json`.
- Existing evaluation: `final_hybrid_evaluation_00_15_run4/runs/<sequence>/hybrid_auto_v1/query_selection.csv`, `reference_selection.csv`, `map/registered_reference_images.txt`, `map/map_statistics.json`, `frame_alignment_hypotheses.json`, `absolute_pose_evaluation_v1/{status.json,method_summary.csv,per_query_results.csv}`, `localization/<method>/localization_per_query.csv`.
- Canonical interpolation implementation: `scripts/analysis/ground_truth.py` (`MAX_GAP_FACTOR=3`, strict no-extrapolation, linear center interpolation and SLERP).
- Diagnostic used the existing `vamr-project` Python environment to validate each RGB timestamp through `GroundTruth.interpolate_rgb`, read event coverage from existing integrity reports, and join saved result files. No pipeline was run.

The EDS supplement’s description of start/end GT coverage gives relevant provenance context but does not imply that all timestamps between those endpoints have valid poses ([source](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Hidalgo-Carrio_Event-Aided_Direct_Sparse_CVPR_2022_supplemental.pdf#page=11)).
