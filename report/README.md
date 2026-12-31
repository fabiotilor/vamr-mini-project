# Report: how to reproduce every number and figure

`report.tex` uses the CVPR author kit (`cvpr.sty`, `ieeenat_fullname.bst`). Build it with:

```bash
cd report
latexmk -pdf report.tex      # or: pdflatex, bibtex, pdflatex, pdflatex
```

All analysis scripts are in `report/analysis/`. Their outputs go to `report/analysis/out/`, and the figures go to `report/figures/`.

**Data used by the report (since 2026-12-20).** Every number and figure comes from two runs on the same 16 maps, the same 22 query frames per sequence and the same trailing windows (5, 10, 20, 50, 100 ms):
- EI-Nexus (`results/wp3_einexus_00_15/`, scored by `einexus_full_evaluate.py` into `analysis/out/einexus_full_queries.csv`);
- WP1/WP2, with Fabio's sweep code (`run_wp2_trailing_window_sweep.py`, commit 6a5e609) run unchanged on the EI-Nexus maps. `wp2_sweep_export.py` writes the compact `analysis/out/wp2_sweep_queries.csv`. The full output is in `~/vamr_data/wp2_sweep_harmonized_00_15/` on the GPU machine; the parts needed for the figures go to `data/wp2_sweep_00_15/` (not in git).

Both runs treat the released poses as event-camera (cam1) poses and remove the same kind of rotation offset. The main comparison uses the best window of each method: E2VID 5 ms, count image 20 ms, time surface 10 ms (tied with 50 and 100), EI-Nexus 20 ms.

All tables and Figs. 1 and 3-6 can be rebuilt from a clone without the dataset or a GPU, with the commands below (Table 1: `docs/eds_sequence_profiles.csv`; Fig. 2 is drawn in LaTeX). Only `wp2_sweep_export.py`, `scene_depth.py` and `einexus_full_evaluate.py` need the raw runs and maps; their outputs are in `analysis/out/`. Sources and hashes: [PROVENANCE.md](PROVENANCE.md).

Run from the repo root:

```bash
python report/analysis/wp2_sweep_export.py data/wp2_sweep_00_15  # compact CSV
python report/analysis/allseq_stats.py           # Tables 2 and 3 and all statistics in the text
python report/analysis/scene_depth.py            # scene depth, cam0/cam1 rotation residuals
python report/analysis/make_allseq_figures.py    # Figs. 3, 4 and 5
python report/analysis/make_failure_figure.py    # Fig. 6
python report/make_figures.py                    # Fig. 1 (representations)
```

**Cross-sequence test (Table 5) and runtime (Table 4), added 2026-12-31.** Raw output: `~/vamr_data/{cross_light_dark_v1,timing_01_v1}` on the GPU machine, copied to `data/` (not in git); the compact CSVs in `analysis/out/` (`cross_*.csv`, `timing_queries.csv`) are in git.

```bash
# GPU machine, scripts copied to ~/vamr_jobs
bash cross_sequence_run.sh       # light maps, dark/HDR queries: WP1/WP2 (cross_sequence_wp2.py) and EI-Nexus (cross_sequence_einexus.sh)
bash timing_run.sh               # per-step times on 01_peanuts_light
python timing_retrieval.py       # NetVLAD retrieval, not covered by the WP1/WP2 per-query timers
# repo root
python report/analysis/cross_sequence_evaluate.py   # Table 5, shared-world-frame check, query-to-map distances
python report/analysis/timing_table.py              # Table 4 (works from the compact CSV without data/)
```

`wp2_sweep_harmonized.py` is the wrapper that ran Fabio's sweep code on the EI-Nexus maps.

Fabio's run5 (`run5_queries.csv`, centred 10 ms window, his own maps), the shared-protocol (00-05) results and the run4 WP1/WP2 results are no longer used. Their scripts and the sections below are kept only for the record.

## 1. Maps and run4 inputs (WP1)

The maps are the run4 hybrid maps of sequences 00–08. They are built with the suite settings (map stride 5, 22 queries, hybrid pairs, mapper seed 42):

```bash
VAMR_DATASET_ROOT=~/vamr_data bash run_own_half.sh            # GPU machine, see the script header
```

## 2. Shared-protocol localization (WP2, WP3, WP4)

`fair_comparison.py` writes poses, diagnostics and per-step timings. For each sequence:

```bash
# GPU machine (CUDA); defaults: --runs ~/vamr_data/own_run4/runs, --data ~/vamr_data
python report/analysis/fair_comparison.py --out ~/vamr_data/fair_v1/main \
    --seqs 00_peanuts_dark 01_peanuts_light 02_rocket_earth_light 03_rocket_earth_dark \
           04_floor_loop 05_rpg_building 06_ziggy_and_fuzz 07_ziggy_and_fuzz_hdr 08_peanuts_running

# mapper-seed maps (built with run_sequence_wp1_wp2.py, mapper_seed 43/44)
python report/analysis/fair_comparison.py --out ~/vamr_data/fair_v1/mapseed43 \
    --runs ~/vamr_data/fair_v1/mapper_seeds/runs --run-subdir seed43 --seeds 42 \
    --seqs 01_peanuts_light 03_rocket_earth_dark

# timing pass on an otherwise idle GPU
python report/analysis/fair_comparison.py --out ~/vamr_data/fair_v1/timing --seeds 42 \
    --seqs 01_peanuts_light 03_rocket_earth_dark

# cross-condition: map of 01 (light), queries from 00 (dark); also runs on Apple MPS
python report/analysis/fair_comparison.py --runs data/own_run4/runs --data data --seq-root data \
    --out report/analysis/out/fair/cross/01_peanuts_light__00_peanuts_dark \
    --seqs 01_peanuts_light --query-seq 00_peanuts_dark --seeds 42
```

Copy `~/vamr_data/fair_v1/{main,mapseed43,mapseed44,timing}` to `report/analysis/out/fair/`. For the mapper seeds, copy each map's `map/reconstruction` to `out/fair/mapseed<s>/<seq>/reconstruction`.

## 3. Evaluation and figures

```bash
python report/analysis/rotation_offset.py      # reference-only rotation offset, cam0 vs cam1 check
python report/analysis/fair_evaluate.py        # tables: summary, per sequence, LOSO window, McNemar, motion, seeds, cross, timing
python report/analysis/make_fair_figures.py    # fair_success_matrix, fair_error_cdf, fair_robustness
python report/analysis/make_failure_figure.py  # failure_examples
python report/make_figures.py                  # representations
python report/analysis/einexus_full_evaluate.py # EI-Nexus 00-15 + window sweep: Table 4, Fig. 4 (einexus_window_sweep, with run5 reference lines)
python report/analysis/allseq_stats.py           # Table 2 and the statistics in the text
python report/analysis/scene_depth.py            # scene depth and cam0/cam1 rotation residuals per map
python report/analysis/make_allseq_figures.py   # Fig. 3b + Fig. 5 (all sequences: run5 + EI-Nexus); needs out/run5_queries.csv
```

### EI-Nexus on all sequences (Table 4, Fig. 5)

Run on the GPU machine with the repository's WP3 notebook code (original protocol), no repository changes. Copies of both job scripts are in `report/analysis/`:

- `~/vamr_jobs/einexus_00_15.sh`: builds the maps of 09–15 with `run_own_half.sh` (run4 procedure), links all 16 into `~/vamr_data/own_run4_00_15`, executes `notebook/vamr_pipeline.ipynb` headless with `VAMR_RUN_WP3=1 VAMR_RUN_WP3_FULL=1` (windows c10ms, t20ms) and packs `~/vamr_data/share/{einexus_results_00_15,own_maps_00_15}.tar.gz`.
- `~/vamr_jobs/einexus_sweep.sh`: runs a copy of the notebook with `WP3_VARIANTS` extended to trailing 5/10/20/50/100 ms (finished c10ms/t20ms runs are reused) and repacks the results.

The RGB/E2VID/count/time-surface columns of Table 4, the all-sequence motion split, and the run5 failure statistics come from Fabio's final WP1/WP2 run ("run5", `final_hybrid_evaluation_00_15_run5_cam1_roff`). A compact copy of its per-query rows is `report/analysis/out/run5_queries.csv`. Its full exports are in `investigation_handoff_20261218/` on branch `fabio/run4-integration` (`run5/absolute_per_query_results.csv`, column `success_0p10m_5deg`). Run5 uses NetVLAD top-10 retrieval from each method's own image, a centred 10 ms window, the best covisibility cluster, and GT treated as cam1, on rebuilt maps with the same 22 query frames. `einexus_full_evaluate.py` scores EI-Nexus in the same frame: the released poses are read as event-camera (cam1) poses, the map is aligned to `T_W_R = T_W_E T_E_R`, and queries are compared with the released pose. Reading them as cam0 instead flips no EI-Nexus query. EDS does not document the frame; cam1 is chosen because it roughly halves the reference rotation residual (`scene_depth.py`, `out/scene_depth.csv`). The "matching all map images" numbers (216/217) are the run4 WP2 rows scored by `einexus_full_evaluate.py`.

Unpack both archives into `data/einexus_00_15/` (`wp3_einexus_00_15/` and `maps/`), and copy the ground truth of 09–15 to `data/gt_only/`. The evaluation scores the saved poses exactly like `fair_evaluate.py` (reference-only Sim(3), gate, rotation offset).

The ground truth for the evaluation comes from the official EDS files in `data/gt_only/<seq>/` (`stamped_groundtruth.txt`, `images_timestamps.txt`).
