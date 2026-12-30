# Luca handover: verify report inputs and provenance

This handover follows the final report in `report/report.tex`. The current machine has all 16 EDS sequence directories under `/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences/`, run5 configuration/log/metadata trees for all 16 sequences, and the WP2 trailing-window sweep output tree. Derived report exports are tracked on `main`; the raw EI-Nexus per-window result tree is on the `luca` line at commit `decd77b`, not in `main`. Please inspect and compare existing artifacts first; the current evidence does not establish that a new GPU experiment is needed.

## 1. Existing files to locate and transfer

### 1.1 EI-Nexus model checkpoint and model package

- **Artifact:** checkpoint used for the report’s `MVSEC_EI_SP_LG_ft_Stage2` model (report states model commit `292d8fd`), plus any model configuration and license/README needed to load it.
- **Related work:** WP3, all 16 sequences and the EI-Nexus columns in report Tables 2–3 and Figures 1, 3–6.
- **Why:** `results/wp3_einexus_00_15/` has per-query results, configs and retrieval pairs, but the checkpoint was not found in the repository or the inspected DATA-drive assets. Its path and exact file hash are **to be confirmed**.
- **Expected location:** **to be confirmed** on Luca’s RTX 3070 machine. The model identifier in the report is known; no checkpoint filename or download location is established by the checked-in files.
- **Action:** locate the exact checkpoint that generated the tracked outputs. Record its filename, byte size, SHA-256, source/revision, and the configuration used. Transfer the checkpoint and its loading/config files to Fabio through the project’s agreed storage route; do not add a large model file to Git unless separately agreed.
- **GPU required:** no, if this is an existing checkpoint. A new inference run is not requested by this item.

### 1.2 WP2 sweep source tree and prepared report inputs

- **Artifact:** the original WP2 sweep output tree and its representation images, plus any matching full run bundle from `~/vamr_data/wp2_sweep_harmonized_00_15/` (path recorded by `report/README.md`).
- **Related work:** WP1/WP2, all 16 sequences; especially report Figures 1 and 6 and the WP2 per-query inputs in `report/analysis/out/wp2_sweep_queries.csv`.
- **Why:** the DATA drive currently has `/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/wp2_event_window_sweep_trailing_5_10_20_50_100ms_cam1/`, with a manifest, per-query CSV, localization directories and representation directory. The report scripts expect a prepared repository-relative tree named `data/wp2_sweep_00_15/`, which is absent. Establish whether the DATA-drive tree contains the exact frame images and ancillary data needed by `report/make_figures.py` and `report/analysis/make_failure_figure.py`.
- **Expected location:** the DATA-drive path above is confirmed; Luca’s original run path is documented in `report/README.md` but must be checked on his machine.
- **Action:** compare manifests, configs and per-query records between Luca’s source and the DATA-drive copy, identify any files not on the DATA drive, and transfer only the missing files. Send the manifest and a concise inventory of directories/files copied. Do not rerun the sweep.
- **GPU required:** no, for locating and copying existing files.

### 1.3 EDS source archives or checksum inventory, if retained

- **Artifact:** original EDS archives or an inventory with archive names/checksums corresponding to the extracted sequence inputs.
- **Related work:** dataset inputs for WP1–WP4 and all report tables/figures.
- **Why:** extracted data for all 16 sequence names is on the DATA drive, while no original EDS archive files were observed in the inspected project tree. The DATA drive may not retain the source archives.
- **Expected location:** **to be confirmed** on Luca’s machine or the original download location.
- **Action:** if archives still exist, report their exact names, sizes and SHA-256 hashes and provide their location or transfer instructions. If they do not exist, state that clearly; do not download duplicate archives before checking the present extracted data.
- **GPU required:** no.

## 2. Existing results to verify

### 2.0 EI-Nexus per-window result tree on the `luca` line

- **Artifact:** the exact tree `results/wp3_einexus_00_15/` introduced by commit `decd77b` (`Add EI-Nexus results for all EDS sequences 00-15 with window sweep`). It contains aggregate CSVs and per sequence/window configs, localization outputs, method summaries, per query CSVs and retrieval-pair files.
- **Related work:** WP3 for the 16 EDS sequences, including all windows used in report Tables 2–3 and Figures 1, 3–6.
- **Why:** current `main` has the derived `report/analysis/out/einexus_full_*.csv` exports, but the analysis code also reads raw retrieval-pair files. A direct run of `python report/analysis/allseq_stats.py` on `main` stops because `results/wp3_einexus_00_15/primary/00_peanuts_dark/t5ms/retrieval_pairs.txt` is absent.
- **Action:** the Git tree contains 484 files. Inspect the tree and report its total size; verify it against Luca’s known source and the tracked derived exports. Tell Fabio that this is the precise generated-results commit/tree needed for full lightweight analysis regeneration. Do not merge or copy the tree during this task.
- **Output to provide:** inventory and comparison result, with missing or differing paths called out. The merge decision remains with the project owners.
- **GPU required:** no.

### 2.0b Sequence profile input on the `luca` line

- **Artifact:** `docs/eds_sequence_profiles.csv`, introduced by commit `f968e77` (`added fabios changes`); `docs/EDS_SEQUENCE_PROFILES.md` accompanies it.
- **Related work:** sequence properties and fast-window classification, report Table 1, and the motion grouping in Figure 5.
- **Why:** `main` does not contain the CSV, but `report/analysis/allseq_stats.py` and `report/analysis/make_allseq_figures.py` read it. This is a confirmed code/data input gap, not a request to recompute the table.
- **Action:** verify the two files on the `luca` branch against the final report’s table and code, then report their exact path/commit as inputs to review for `main`. Do not copy them into `main` during this audit.
- **Output to provide:** validation note and exact file status.
- **GPU required:** no.

### 2.1 WP2 sweep outputs versus checked-in exports

- **Artifact:** `per_query_results.csv`, `experiment_manifest.json`, sequence localization summaries and any per-method metadata in the DATA-drive sweep tree.
- **Related work:** WP1/WP2, all 16 sequences; `report/analysis/out/wp2_sweep_queries.csv`; report Tables 2–3 and Figures 1, 3–6.
- **Why:** the report’s checked-in compact export is used by `report/analysis/allseq_stats.py`, while the matching run outputs are on the DATA drive. This audit found a complete named output tree but has not performed a row-by-row or hash comparison.
- **Action:** check sequence/window/query counts, success and pose fields, calibration/frame conventions, code revision and timestamps against the checked-in CSV and report README. Send a short mismatch list or confirm exact agreement with file checksums.
- **Output to provide:** verification note and hashes; copy any missing source metadata to Fabio’s agreed DATA-drive project directory.
- **GPU required:** no.

### 2.2 WP3 EI-Nexus result provenance

- **Artifact:** tracked outputs under `results/wp3_einexus_00_15/` compared with Luca’s original run outputs and logs, if retained.
- **Related work:** WP3; report Tables 2–3 and Figures 1, 3–6.
- **Why:** tracked outputs cover the reported sequences/windows, but the source checkpoint and exact execution provenance are unresolved.
- **Action:** verify the reported `c10ms` and trailing window results, sequence/query counts, model identifier, code revision, camera/GT convention, and whether the model weights match item 1.1. Distinguish exact matches from missing historical evidence; do not regenerate results to fill documentation gaps.
- **Output to provide:** run-to-repository mapping (sequence, window, config, result path, model hash, run/code revision) and any existing logs/config snapshots.
- **GPU required:** no, if existing records are available.

### 2.3 Final WP1/WP2 run5 metadata

- **Artifact:** configs, `run_metadata.json`, comparison/alignment/protocol metadata and per-query outputs from `final_hybrid_evaluation_00_15_run5_cam1_roff`.
- **Related work:** WP1/WP2 across all 16 sequences; report’s source for RGB/E2VID/count/time-surface comparisons.
- **Why:** the DATA drive has this tree and logs for each sequence, but its exact relation to report exports and the code checkout should be documented. Main result outputs are already included in the report analysis exports.
- **Action:** confirm the run’s code revision, run completion status, E2VID checkpoint hash, cam1 ground-truth interpretation, rotation-offset procedure, selected windows and output rows against the report. Record incomplete or contradictory records explicitly.
- **Output to provide:** per-sequence status and a manifest/config/log list. Copy only provenance files missing from the DATA-drive copy.
- **GPU required:** no.

## 3. Experiments that genuinely need the RTX 3070

**None established at this stage.** Existing WP1/WP2 and EI-Nexus outputs are present in the checked-in report result exports, and substantial raw run artifacts are present on the DATA drive. Do not rerun map building, localization, E2VID or EI-Nexus sweeps unless the result comparison in sections 2.1–2.3 identifies a concrete missing output required by the report and confirms it cannot be recovered from existing files. If such a case is found, first send the exact missing sequence/window/query/artifact and why existing outputs cannot satisfy it. Any execution command/output root is **to be confirmed** after that review.

## 4. Information Luca needs to confirm

1. Exact EI-Nexus checkpoint path, filename, SHA-256, source/revision and loader config used for the reported `MVSEC_EI_SP_LG_ft_Stage2` model.
2. Whether the DATA-drive WP2 sweep directory is a complete copy of the original `~/vamr_data/wp2_sweep_harmonized_00_15/` and whether it includes the representations and frame images needed by report figures.
3. Exact code checkout/commit used for the WP3 notebook runs and for each final WP1/WP2 run if available. The WP2 sweep report documents commit `6a5e6098acace0ebc6cc199eaf60345ad6fd6d01`; confirm the run metadata agrees.
4. Whether original EDS archives remain available and, if so, their exact locations and hashes. Extracted sequence directories are present on the DATA drive.
5. Any unavailable logs or metadata that prevent connecting the tracked report CSVs to the original runs. Mark these as unavailable rather than reconstructing or guessing them.

Send the inventory and any agreed transfer to the project owner. Do not overwrite the report’s checked-in outputs or start a new GPU run for this handover.

## 5. Cross-sequence illumination generalization (blocked pending world-frame evidence)

### Purpose and pairings

Measure whether a map built exclusively from a light recording can localize event queries from a separate dark/HDR recording of the same scene. The report's `event_cam1` ground-truth convention is authoritative. The map source supplies map images and map-building inputs only; the query source supplies query images/events and query ground truth only.

| Map source (light) | Query source (dark/HDR) |
| --- | --- |
| `01_peanuts_light` | `00_peanuts_dark` |
| `02_rocket_earth_light` | `03_rocket_earth_dark` |
| `06_ziggy_and_fuzz` | `07_ziggy_and_fuzz_hdr` |

The six extracted GT files and extraction manifests inspected so far do not establish a shared world origin or provide an independent transform for any pair. Similar numeric coordinates do not establish a common frame. The script therefore refuses to run until an independently evidenced, query-independent transform is provided for every pair. Do not fit that transform using the evaluation query poses. To unblock the experiment, provide authoritative per-pair coordinate-frame metadata or another independently validated source that gives `T_W_query_W_map`, with source files and SHA-256 hashes, and populate the alignment manifest described by the script. Until then, no cross-sequence accuracy may be reported.

### Script and commands

- Script: `scripts/analysis/dataset/run_cross_sequence_evaluation.py`
- Default output root: `/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/cross_sequence_light_to_dark_v1/`
- Alignment manifest prerequisite: `/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/cross_sequence_world_alignment_v1.json`

Run preflight first. It checks the six sequence inputs, config snapshots, calibration archives, E2VID assets, output path, and alignment manifest. It performs no GPU processing and exits blocked while the validated pair transforms are missing:

```bash
conda run -n vamr-project python scripts/analysis/dataset/run_cross_sequence_evaluation.py \
  --sequence-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences \
  --config-dir /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run5_cam1_roff/configs \
  --output-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/cross_sequence_light_to_dark_v1 \
  --alignment-manifest /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/cross_sequence_world_alignment_v1.json
```

Only after the alignment evidence is independently validated and preflight reports `ready`, run the experiment with the same arguments plus `--execute`:

```bash
conda run -n vamr-project python scripts/analysis/dataset/run_cross_sequence_evaluation.py \
  --sequence-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences \
  --config-dir /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run5_cam1_roff/configs \
  --output-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/cross_sequence_light_to_dark_v1 \
  --alignment-manifest /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/cross_sequence_world_alignment_v1.json \
  --execute
```

The default protocol uses the report's trailing windows `[t-L, t)` at 5, 10, 20, 50 and 100 ms, 22 queries per pair, map stride 5, and unchanged success thresholds of 0.10 m and 5 degrees. Window durations, query count and map stride are configurable. The run requires the extracted EDS sequences, the six matching run5 config snapshots, their calibration archive, the configured E2VID checkpoint and repository, the `vamr-project` environment with the existing WP1/WP2 dependencies, and a working CUDA GPU. No EI-Nexus checkpoint is required for this WP1/WP2 experiment.

### Expected artifacts and Luca handoff

The script creates a new output root and refuses to overwrite an existing one. It writes `run_manifest.json`, `run.log`, a preserved copy of the validated alignment manifest, `combined_per_query_results.csv`, and `combined_summary.csv`. Each pair gets its own directory with map-source outputs, query runs per event window, exact generated configs, reference-only map alignment diagnostics, `per_query_results.csv`, `pair_summary.csv`, and `pair_status.json`. Per-query rows record success, localization failure, invalid ground truth, or execution failure and the associated reason.

Luca: after the alignment prerequisite has been satisfied, run the exact command above and provide the complete output directory, logs, configs, manifests, and per-pair plus aggregate results for the report. Preserve the command, environment/software revisions, inputs and hashes. Report failed, skipped, and invalid-GT queries with their reasons alongside the aggregate localization statistics. Do not run `--execute` while any pair's independent world-frame transform remains unvalidated.
