# WP2 event-window sweep summary

The selected configuration is trailing 10 ms, `[t - 10 ms, t)`, for count, time surface, and E2VID. It improved the reported success rate over historical centered 10 ms for all three WP2 methods. For example, E2VID achieved 230/242 (95.04%) on the pooled 11-sequence query set.

The project does not define a substantiated subject taxonomy for these sequences, so each sequence is the subject-level unit. Overall rows pool query records across the 11 sequences. Success rate uses valid-ground-truth rows as its denominator. Error medians and P95 values use only valid-ground-truth rows with returned poses and finite errors; failed localizations and invalid-GT rows do not enter error percentiles. Invalid GT and localization failures are reported separately.

Historical centered 10 ms rows come from the saved run5 evaluation and are labeled `centered_historical`. They are not pooled with trailing experiments. WP1 RGB is a fixed baseline evaluated once per sequence.

## 50/100 ms time-surface anomaly

Event counts differed for 231/242 query pairs between 50 and 100 ms, but generated time-surface PNGs, SuperPoint feature files, and LightGlue match files were byte-identical for all 242. The sweep uses distinct duration-specific localization directories and cache fingerprints. With tau=5 ms and uint8 rounding, the maximum contribution of an event at least 50 ms old is `255 × exp(-50/5) ≈ 0.012`, which rounds to zero. The added events therefore disappear from the quantized time surface. This explains the identical 50/100 ms downstream results as representation quantization rather than cache reuse.

For trailing 10 ms, representation PNGs, feature files, and match files differ from each of 5, 20, 50, and 100 ms for all 242 queries. This audit found no duration-cache collision affecting the selected 10 ms results. It is an artifact-level consistency check, not an independent rerun; retain the results as sweep evidence and avoid presenting the 50/100 ms equality as evidence that window duration is generally irrelevant.
