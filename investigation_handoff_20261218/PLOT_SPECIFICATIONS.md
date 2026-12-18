# Plot and table specifications

Use copied `plot_data/run5_per_query.csv` for accuracy/GT/per-query fields and `plot_data/run5_localization_diagnostics.csv` for matching/PnP fields. Sequence aggregates are in `run5/per_sequence_summary.csv`; pooled values in `run5/modality_summary.csv`. Keep EI-Nexus plots in a separate panel/file.

| Figure/table | Question and data | Calculation / axes / qualifications |
|---|---|---|
| Overall success | How often does each run5 method satisfy joint accuracy? `modality_summary.csv` | successes / valid GT; bars on 0–100%, four methods; annotate denominators 256. Exclude unavailable GT; pooled queries. |
| Per-sequence success | Which sequences drive the aggregate? `per_sequence_summary.csv` | success_rate_among_valid_gt ×100, grouped method; x sequence; annotate n=4/5/22, show unavailable 10/15 as NA not zero. |
| Translation and rotation errors | What are error tails? per-query CSV | valid GT and returned finite poses; empirical CDFs or box/violin; meters and degrees separate panels. State conditional-on-returned denominator. Consider log scale for gross tails. |
| Runtime | What is the query-side cost? localization diagnostics plus representation metadata/per-query CSV | median/P95 per method; seconds; state whether representation generation is included and exclude mapping. Current aggregate runtime n=308, explain why it differs from pose query n=352. |
| Accuracy-runtime trade-off | Does added latency buy accuracy? pooled summary | x median seconds, y joint success %, annotate modality and n; do not imply end-to-end latency. |
| GT coverage | How much can be scored? `groundtruth_availability.csv` | valid of 22 per sequence, stacked valid/unavailable counts; alignment unavailable marked separately. |
| Sequence 13 diagnostic | Why are E2VID poses inaccurate? all pose + diagnostic query CSV | x frame; top translation error cm with 10 cm line; second rotation deg with 5° line; lower panels feature count, 3D correspondences, PnP inliers/grid coverage. Highlight E2VID all-returned 13/22 success. Diagnostics are correlational. |
| EI-Nexus window sweep (separate) | Which EI-Nexus trailing window performs best? `ei_nexus/einexus_full_summary.csv`, per-sequence CSV | successes/242 for t5/t10/t20/t50/t100; Wilson intervals if recomputed; separate c10 point. Original protocol only, 11 full-GT sequences. |
| Sequence-level modality table | What are successes, returns and errors per sequence? `per_sequence_summary.csv` | Report n-valid, returns, successes/rate, median/P95 translation/rotation, runtime. Retain unavailable GT as NA. |
| Method/protocol reconciliation table | What data can be compared? report text + run5 aggregate + EI-Nexus files | Keep run5 and EI-Nexus in separate columns; document differing retrieval/map/frame assumptions. |

No run5 per-query EI-Nexus rows exist in this package. Do not combine them with these four methods in one controlled-protocol claim.
