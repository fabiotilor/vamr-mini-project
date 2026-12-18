# Methodology and limitations

## Confirmed from run5 configuration/code/artifacts

- 22 planned queries per sequence; map stride 5; 10 ms event window; time-surface tau 5 ms; E2VID uses 1 s warm-up and independent recurrent state per query. These settings can create close temporal query/map pairs; adjacency should be quantified from `query_selection.csv`, `reference_selection.csv` and prepared metadata before claiming broad viewpoint generalization.
- Four compared modalities share map/run framework, but do not share identical representation compute cost. E2VID representation generation dominates its runtime (about 10 s pooled median vs ~1 s for RGB and event images); report runtime labels must say which stages are included.
- Alignment is reference-only and then reused for queries; it is not independent absolute ground truth validation. `R_off` is fit on registered references and applied to query orientations in-sample at the sequence calibration level.
- Explicit frame assumption is uncertain and conflicts with Luca report's cam0 statement.
- GT coverage is partial on 04/05/12 and absent on 10/15 due to alignment gate.
- Run5 event-image methods use a 10 ms window; a single fixed window may favor some motion regimes. This run does not itself establish optimality.
- Sequence 13 E2VID returns all poses but many exceed translation limit while rotations stay small. PnP/matching diagnostics should be used to investigate cause; do not infer cause from errors alone.

## Additional concerns to verify before making claims

- Compute temporal gap between every query and nearest registered reference image; 5-frame adjacency is only a proxy and cannot establish a new-viewpoint relocalization test.
- Determine whether selection, 10 ms window and modality-specific settings were chosen using the same sequences; possible tuning dependency.
- Stage runtime summaries count 308 runtime rows, unlike 256 valid pose rows; explain non-accuracy rows/runtime scope and exclude map-building unless intended.
- Confirm GPU use, peak allocation and host peak memory from run metadata/stage records. Current live driver probe failed.
- Partial GT and failed alignment may bias dataset-wide interpretation; no score should be imputed for unavailable GT.
- RANSAC seeds and mapping seed are fixed in config; robustness across seeds is not established by the run5 aggregate.
