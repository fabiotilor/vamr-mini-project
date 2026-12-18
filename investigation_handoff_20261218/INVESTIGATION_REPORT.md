# Investigation findings and source reconciliation

## Evidence and safety record

At start: workspace cwd `/home/fabio/VAMR-run4-integration`; branch `fabio/run4-integration`; HEAD `9cfca11e58b81afebc1b636f898e8b18ec98fb64`; two pre-existing modified files (`scripts/analysis/check_rotation_offset.py`, `scripts/analysis/dataset/run_sequence_wp1_wp2.py`). They remain modified and untouched. `origin/luca/main` was absent in this clone; report evidence was inspected from the separate `/home/fabio/vamr-mini-project` clone's `origin/luca` commit `5769ff783f98b22cdb99a5b8f5be4ce2371e766c`. No branch checkout, merge, commit, push or canonical experiment mutation was done. DATA was mounted with 472 GiB free; the local root/workspace disk had 7.1 GiB free. Final status and free space are recorded in the handoff manifest/evidence.

## Independent source summaries

**Luca report:** title “Relocalizing an Event Camera in a Map Built from Ordinary Images”; CVPR-style 9-page paper, source and PDF included. It frames WP1 RGB map, WP2 event-image representations, WP3 EI-Nexus, WP4 robustness. Its main controlled shared-protocol experiment is 00–05; its all-sequence EI-Nexus sweep uses the original protocol. Numerical claims include 88-query 00–03 comparison and a separate 242-query EI-Nexus table. The report explicitly notes these protocols differ. Its TODO inventory is in `REPORT_TODO_INVENTORY.md`.

**fabio implementation and DATA:** current code branch commit above, DATA run5 `final_hybrid_evaluation_00_15_run5_cam1_roff`, aggregate directory `analysis/dataset_summary_20261218_100338`. Run5 covers 16 sequences, 22 planned queries per sequence and four methods. 256 GT-valid rows per method; successes: RGB 254, E2VID 241, count 182, time surface 168. Results and denominators are documented in `RUN5_METRICS.md` and machine-readable copied data.

**EI-Nexus:** original Luca report experiment remains separate under `ei_nexus/`; its t20 window reports 190/242. It cannot be treated as run5 WP2 data or as a controlled method comparison without qualification.

**Hardware/software measured locally:** CPU i7-4770, 4C/8T, 31 GiB visible RAM, Ubuntu 22.04.5, kernel 6.8.0-149, DATA on 1 TB rotational WDC NTFS disk, 472 GiB free. Current NVIDIA driver query failed; GPU identity/VRAM/CUDA availability were not verified live. Conda project spec pins Python 3.12 / Torch 2.7.1 cu128 / PyCOLMAP CPU; active shell is base Python 3.13.11. The report's RTX 3070/12-thread machine statement is not corroborated and may describe another host.

## Explicit reconciliation table

| Report item | Latest report (Luca branch) | Current evidence (fabio branch / DATA) | Required action |
|---|---|---|---|
| Experimental results | 00–03 shared protocol, 88 queries; EI-Nexus original protocol 242 queries. Values include RGB 239/242 and EI-Nexus t20 190/242 in Table 4. | Run5 256 valid queries per modality; success RGB 254, E2VID 241, count 182, time surface 168. | Rebuild result tables and claims from run5 only after report author resolves protocol/frame assumption. Do not overwrite EI-Nexus values. |
| EI-Nexus | Separate WP3 original protocol with own retrieval and window sweep. | Original EI-Nexus artifacts are from Luca report experiment, not run5. | Preserve as separate dataset and qualify any juxtaposition. |
| Hardware | Prose states RTX 3070 8 GB + 12-thread CPU; TODO for map-registration wording. | Local CPU/RAM/OS/storage measured; live NVIDIA query failed. | Identify actual experiment host from run metadata/logs and recover GPU/driver evidence. |
| Software | Report references GPU machine and Apple MPS; version details incomplete. | Current YAML specifies Python 3.12, Torch 2.7.1 cu128, CPU PyCOLMAP 4.2.1; live driver unavailable. | Match each experiment to captured run environment; collect CUDA status and package versions. |
| Calibration/GT convention | Assumes released EDS GT is cam0/RGB and converts with inverse `T_E_R`; acknowledges ambiguity. | Run5 config states `event_cam1`; current code applies inverse extrinsic for RGB→event conversion; config says not independently established from EDS docs. | Resolve convention from primary provenance or report both hypotheses; do not silently choose. |
| Figures/tables | Figures 1–6 and Tables 1–4; old protocol/populations, plus EI-Nexus sweep. | Run5 per-query error, return and matching/PnP diagnostic data copied. | Regenerate run5 plots/tables per `PLOT_SPECIFICATIONS.md`; preserve EI-Nexus sweep separately. |
| Methodology | Shared NetVLAD count-image retrieval, 10 candidates, pooled PnP; original WP3 differs. | Run5 has fixed 10 ms event window, 5 ms time-surface tau, 1 s E2VID warm-up, 10 temporal neighbors/map stride 5, RANSAC threshold 12 px, reference-only Sim(3), in-sample R_off. | Document exact run5 protocol and identify untested generalization/tuning dependencies. |

## Results interpretation

Run5 event methods return poses frequently, but return rate is not accuracy: count returns 255/256 and time surface 256/256 while only 71.1% and 65.6% meet the joint criterion. E2VID is slower (median ~10.1 s vs ~1.0–1.2 s), but reaches 94.1%. Sequence 13 is a strong diagnostic: E2VID returns all 22, 13 pass; rotation errors are small while translation errors cross the threshold for many. Run5 reports diagnostic columns adequate to investigate feature/match/PnP hypotheses, but no single failure cause is confirmed by aggregate data.

## Verified vs interpretation vs remaining uncertainty

Verified: branch hashes/status, mounted DATA/free space, CSV/JSON aggregates and denominators, sequence coverage, configs and calibration examples, environment YAML, current CPU/RAM/OS/storage, report source/PDF, EI-Nexus summary values.

Interpretation/recommendation: report claims should be regenerated from actual source artifacts; report and run5 GT conventions conflict; hardware requirements should remain cautious until actual stage host/GPU data is extracted; fixed-window results and close map/query timing limit generalization.

Unresolved: authoritative EDS GT camera frame; experiment host identity and live GPU/driver/CUDA; RAM topology; primary cause of sequence 13 errors; temporal novelty of query views; tuning independence; map-seed spread and inlier threshold generalization; report author/affiliation names.
