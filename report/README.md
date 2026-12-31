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

## Files in `analysis/`

| File | Role |
|---|---|
| `allseq_stats.py`, `make_allseq_figures.py`, `make_failure_figure.py`, `timing_table.py` | tables, figures and statistics from the CSVs in `out/` |
| `cross_sequence_evaluate.py` | Table 5; from `out/cross_queries.csv`, or from the raw poses if `data/` is present |
| `einexus_full_evaluate.py`, `wp2_sweep_export.py`, `scene_depth.py` | write the CSVs in `out/` from the raw runs |
| `map_scoring.py` | shared code: map alignment, alignment check, rotation offset, pose scoring |
| `einexus_00_15.sh`, `einexus_sweep.sh`, `wp2_sweep_harmonized.py`, `cross_sequence_*.{sh,py}`, `timing_run.sh`, `timing_retrieval.py` | the experiments, run on the GPU machine |
| `figure_inputs/` | images shown in Figs. 1 and 6 |

## Raw data (only needed to rebuild the CSVs)

- Maps of all 16 sequences: built with the hybrid settings (map stride 5, 22 queries, mapper seed 42) by `run_own_half.sh` on the GPU machine. Unpack them to `data/einexus_00_15/maps/`.
- Ground truth: the official `stamped_groundtruth.txt` and `images_timestamps.txt` of each sequence, in `data/gt_only/<seq>/`.
- `python report/analysis/einexus_full_evaluate.py` then rescores the EI-Nexus poses in `results/wp3_einexus_00_15/`: reference-only Sim(3), alignment check, rotation offset.

Earlier experiments that the report does not use (shared protocol on 00-05, run5 comparison, cam0 offset study, first draft) were removed on 2026-12-31. They are in the git history up to commit `5984b64`.
