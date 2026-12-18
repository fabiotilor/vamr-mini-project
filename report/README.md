# Report: how to reproduce every number and figure

`report.tex` uses the CVPR author kit (`cvpr.sty`, `ieeenat_fullname.bst`). Build it with:

```bash
cd report
latexmk -pdf report.tex      # or: pdflatex, bibtex, pdflatex, pdflatex
```

All analysis scripts are in `report/analysis/`. Their outputs go to `report/analysis/out/`, and the figures go to `report/figures/`.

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
python report/analysis/einexus_full_evaluate.py # EI-Nexus 00-15 + window sweep: Table 4, Fig. 5 (einexus_window_sweep)
```

### EI-Nexus on all sequences (Table 4, Fig. 5)

Run on the GPU machine with the repository's WP3 notebook code (original protocol), no repository changes. Copies of both job scripts are in `report/analysis/`:

- `~/vamr_jobs/einexus_00_15.sh`: builds the maps of 09–15 with `run_own_half.sh` (run4 procedure), links all 16 into `~/vamr_data/own_run4_00_15`, executes `notebook/vamr_pipeline.ipynb` headless with `VAMR_RUN_WP3=1 VAMR_RUN_WP3_FULL=1` (windows c10ms, t20ms) and packs `~/vamr_data/share/{einexus_results_00_15,own_maps_00_15}.tar.gz`.
- `~/vamr_jobs/einexus_sweep.sh`: runs a copy of the notebook with `WP3_VARIANTS` extended to trailing 5/10/20/50/100 ms (finished c10ms/t20ms runs are reused) and repacks the results.

Unpack both archives into `data/einexus_00_15/` (`wp3_einexus_00_15/` and `maps/`), and copy the ground truth of 09–15 to `data/gt_only/`. The evaluation scores the saved poses exactly like `fair_evaluate.py` (reference-only Sim(3), gate, rotation offset).

The ground truth for the evaluation comes from the official EDS files in `data/gt_only/<seq>/` (`stamped_groundtruth.txt`, `images_timestamps.txt`).
