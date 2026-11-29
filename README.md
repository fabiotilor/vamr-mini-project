# VAMR Mini-Project: Event Camera Relocalization

This repository contains the WP2 work for **Relocalizing an Event Camera in a Map Built from Ordinary Images**. The current validated localization baseline uses event count images or time surfaces, SuperPoint/LightGlue matching, an RGB-derived COLMAP map, HLoc/PyCOLMAP pose estimation, and ground-truth evaluation.

The saved event localization experiment covers four queries at two timestamps from `01_peanuts_light`. It is a failure-analysis baseline, not a representative estimate of general event-camera localization performance. See [the WP2.6 report](WP2.6_FAILURE_ANALYSIS.md) and [dataset/specification audit](docs/PROJECT_AUDIT.md) for scope and limitations.

## Repository layout

- `data/`: original archives and extracted sequence data, local only
- `colmap/`: nested COLMAP checkout, build, and local user modifications
- `hloc/`: nested HLoc checkout
- `scripts/`: reproducibility entry points and analysis scripts
- `docs/`: dataset and teammate handoff notes
- `environment.yml`: the single Python environment specification
- `WP2.6_FAILURE_ANALYSIS.md`: saved experiment results and failure diagnosis

Root analysis scripts run from the repository root. Set `PYTHONPATH=hloc` when an operation imports HLoc, as shown below.

## Dataset download

Dataset archives and extracted data are intentionally excluded from this Git repository; the root `.gitignore` ignores `data/`. Download only the EDS **Archive file** format from the [official EDS dataset page](https://rpg.ifi.uzh.ch/eds.html), not the much larger Pocolog or Rosbag formats. Extract the selected archive under the repository's `data/` directory.

Use these exact sequence subjects:

| Use | EDS subject / archive | Purpose |
|---|---|---|
| Required to reproduce this repository's saved baseline | `01_peanuts_light` (`01_peanuts_light.tgz`) | The current maps, queries, evaluations, and visualization scripts use this subject. Extract it as `data/01_peanuts_light/`. |
| Recommended additional scene | `02_rocket_earth_light` (`02_rocket_earth_light.tgz`) | A distinct scene for extending the evaluation beyond Peanuts. |
| Optional Peanuts contrast | `00_peanuts_dark` (`00_peanuts_dark.tgz`) **or** `08_peanuts_running` (`08_peanuts_running.tgz`) | Choose dark lighting or motion, respectively; neither is needed for the saved baseline. |

Most analysis scripts currently hard-code `data/01_peanuts_light`. The other subjects are download recommendations only; adapt the data paths and validate each subject's calibration and ground truth before running the localization pipeline on them. Do not commit extracted datasets, archives, maps, or generated experiment outputs.

## Getting Started

Install Conda or Miniconda, then create and activate the project environment:

```bash
conda env create -f environment.yml
conda activate vamr-project
```

To update an existing environment after `environment.yml` changes:

```bash
conda env update -f environment.yml --prune
```

The environment uses the `pytorch`, `nvidia`, and `conda-forge` channels with `nodefaults` and flexible channel priority. PyTorch 2.7.1 and torchvision 0.22.1 use the official CUDA 12.8 wheels because the Conda channels do not provide that requested combination. Those wheels bundle the CUDA runtime, so a system CUDA toolkit is not required; GPU execution still requires a compatible NVIDIA driver. CPU Ceres, ONNX Runtime, and PyCOLMAP builds are pinned to avoid incidental CUDA 13.x dependencies. OpenCV 5.1.0.95 is installed once from pip, and the Rerun SDK supplies the CLI in the same environment.

COLMAP's C++ build has separate system requirements. On Ubuntu, install the build tools and libraries required by the checked-out COLMAP version (CMake, C++ compiler, Ninja, Boost, Eigen, Ceres, and the selected GUI/graphics dependencies) before building it. The Python environment includes pycolmap but does not build the local COLMAP checkout. Preserve the nested COLMAP checkout and its local mapper changes.

## Reproduce the saved WP2 baseline

With the Conda environment active and local dataset/map artifacts available:

```bash
PYTHONPATH=hloc python scripts/analysis/evaluate_event_localization.py
PYTHONPATH=hloc python scripts/analysis/diagnose_wp26_event_baseline.py --rgb-control-summary-only
```

The first command recomputes pose error metrics from saved localizations. The second audits saved event results and summarizes saved RGB control outputs. Do not pass `--relocalize-rgb` unless deliberately rerunning matching/localization.

Event representation scripts are `scripts/analysis/build_event_representations.py` (counts and time surfaces) and `scripts/analysis/visualize_event_rgb.py` (polarity color composites). They write into `data/01_peanuts_light/` and require the full extracted sequence.

To create the report-oriented Rerun recording and play it (the previous recording is backed up after successful generation):

```bash
PYTHONPATH=hloc python scripts/analysis/visualize_wp2_rerun.py
rerun data/01_peanuts_light/event_feature_test/wp26_diagnostics/wp2_queries.rrd
```

In the recording, **green** cameras are the single ground-truth event-camera pose at each timestamp, **orange** cameras are count-image or time-surface estimates, and **muted blue** cameras show the RGB reference trajectory. Expand `world/event_localization` to compare poses; the `pose_comparisons` children draw center-to-center translation-error segments. Select query frame 500 or 1770 on the `query_frame` timeline to inspect that timestamp's pair of estimates and shared ground truth. The static overview always retains all six event-camera poses. Under `world/diagnostics`, each representation image is overlaid with exact saved PnP inlier pixels (green), outlier pixels (red), and the 4×4 grid, beside saved coverage, match-count, and pose-error statistics. Report screenshots, when captured, belong in `data/01_peanuts_light/event_feature_test/wp26_diagnostics/figures/`.

### Rerun visualization

The frame 500 comparison below shows the ground-truth event-camera center in green alongside the COLMAP point cloud. The recording also includes the orange count-image and time-surface estimates and the RGB reference trajectory.

![Rerun frame 500: ground-truth event-camera pose with the reconstructed point cloud](docs/images/wp2-rerun-frame-500.png)

Data archives and derived reconstructions are intentionally excluded from Git. Locally available data, extraction state, evidence, and recommended next sequence are documented in [docs/PROJECT_AUDIT.md](docs/PROJECT_AUDIT.md). These setup instructions do not download or extract data.
