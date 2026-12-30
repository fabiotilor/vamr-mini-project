# VAMR report rework evidence package

This is an investigation handoff for a teammate revising the final report. It does not modify the Luca report, fabio source implementation, or canonical DATA experiment outputs.

## Source hierarchy

- Luca report: read-only report at Luca commit `5769ff783f98b22cdb99a5b8f5be4ce2371e766c` in `/home/fabio/vamr-mini-project`; PDF and LaTeX source are copied under `report_todo_inventory/`.
- Current code: active workspace branch `fabio/run4-integration`, commit `9cfca11e58b81afebc1b636f898e8b18ec98fb64`. Existing modified files were preserved.
- Latest measurements: DATA run `/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run5_cam1_roff` and its `analysis/dataset_summary_20261218_100338` outputs.
- EI-Nexus: separate Luca-branch experiment and exports in `ei_nexus/`. Do not merge its rows into run5 modality aggregates.

## Package map

- `INVESTIGATION_REPORT.md`: source reconciliation and findings.
- `HARDWARE_INVENTORY.md`, `hardware/`: measured workstation facts and raw command output.
- `HARDWARE_REQUIREMENTS.md`: evidence-supported tiers and limits.
- `SOFTWARE_ENVIRONMENT.md`, `software_environment/`: environment export and package inventory.
- `RUN5_METRICS.md`, `run5/`, `plot_data/`: pooled summaries, per-sequence summaries, all 1,408 localization diagnostic rows, and all 1,408 absolute-pose query rows.
- `EI_NEXUS_INVENTORY.md`, `ei_nexus/`: original protocol exports, kept separate.
- `GROUND_TRUTH_AND_CALIBRATION.md`, `calibration_and_ground_truth/`: calibration and frame convention review.
- `METHODOLOGY_AND_LIMITATIONS.md`, `methodology/`: caveats.
- `PLOT_SPECIFICATIONS.md`: precise plot/table instructions.
- `REPORT_TODO_INVENTORY.md`: report TODOs, unresolved questions and required evidence.
- `MANIFEST.csv`: source and destination paths, type, description and SHA-256 where practical.

Large canonical reconstructions, model checkpoints and source recordings are not copied. Their exact source paths are in the manifest and remain on the DATA drive. Run5 plot-data CSVs are copied, so plots of metrics and localization diagnostics can be regenerated independently of those large files.

## Key verified run5 aggregate

Among 256 valid GT query rows per method, joint success (translation ≤0.10 m and rotation ≤5°) is: RGB 254/256 (99.22%), E2VID 241/256 (94.14%), count 182/256 (71.09%), time surface 168/256 (65.63%). Sequences 10 and 15 have unavailable GT due to alignment failure and are excluded, not failures. See `RUN5_METRICS.md` for all denominators and per-sequence coverage.

## Important discrepancy requiring report-author decision

The Luca report assumes released poses are cam0/RGB and converts using `T_W_E = T_W_R @ inverse(T_E_R)`. Run5 configurations state `released_ground_truth_frame: event_cam1`, and the evaluator’s event-camera path converts RGB poses with `inverse(T_E_R)` when needed. The run5 frame assumption is explicitly not independently established from original EDS documentation. Preserve both facts and the uncertainty until source documentation is resolved.
