# VAMR Mini-Project: Current Status and Results

**Working report — 14 December 2026**
**Project:** Event-Camera Relocalization in an RGB-Derived Sparse Map
**Status:** WP1/WP2 run4 evaluation available; WP3 EI-Nexus is implemented on the run4 protocol but not yet run on the run4 data.

> This is a temporary technical status report for the integration branch. It is not the final paper and does not replace the repository's main `README.md`. Metrics below describe the current saved run4 evidence and should be rechecked against the raw aggregate files before final submission.

## 1. Project objective

The project investigates whether an event camera can localize against a sparse 3D map reconstructed from ordinary RGB images. The pipeline separates map construction from query-time localization:

1. Build a 3D map from selected RGB reference images.
2. Convert event streams into image-like representations.
3. Match query representations to RGB map images.
4. Lift 2D image correspondences to 3D map points.
5. Estimate the event-camera pose and compare it with ground truth where the ground-truth convention and coverage permit.

The current validated work is primarily WP1 mapping and WP2 localization. WP3 explores EI-Nexus as an alternative event-image matching route; its notebook implementation is complete but has not yet produced run4 results.

## 2. Current implementation

### 2.1 Hybrid sparse mapping

The current hybrid mapping path is implemented through `scripts/run_sequence_wp1_wp2.py` and its supporting modules. Its main stages are:

- SuperPoint feature extraction on RGB reference images.
- Candidate image-pair generation using temporal neighbours and NetVLAD retrieval.
- LightGlue feature matching on selected pairs.
- Fresh geometric verification with COLMAP.
- Incremental mapping, with up to eight initialization attempts.
- No exhaustive-pair fallback in the hybrid mapping path.

The exhaustive reconstruction is retained as a comparison baseline. The main mapping-efficiency metric is the reduction in generated/verified map image pairs, not a claim that every downstream stage or total runtime improves by the same factor.

### 2.2 WP2 localization

The evaluated representations are:

- `WP1_RGB`
- `WP2_E2VID`
- `WP2_time_surface`
- `WP2_count`

The run4 primary evaluation uses 22 query frames per sequence and centred 10 ms event windows, represented as the half-open interval `[t - 5000 us, t + 5000 us)`. Pose success is assessed at the current threshold of **0.10 m translation and 5 degrees rotation**.

### 2.3 WP3 EI-Nexus experiment

The notebook's WP3 section matches an EI-Nexus event voxel grid (16 bins) directly against grayscale map frames, using the pretrained `MVSEC_EI_SP_LG_ft_Stage2` SuperPoint/LightGlue checkpoint at EI-Nexus commit `292d8fd`. It reuses the run4 protocol unchanged: the same sequences, hybrid maps, query frames (22 primary, 12 supplementary for 04/05/12), `cam1` model, 12 px RANSAC, reference-only Sim(3) with its quality gate, `rgb_cam0 → event_cam1` GT assumption and 0.10 m / 5° threshold. It records the same per-query PnP diagnostics (inliers, occupied 4×4 cells, inlier bounding-box fraction). Results are written per sequence under `wp3_einexus_v1/<query set>/<sequence>/<variant>/` and never into run4.

Deliberate differences from WP2, to be disclosed:

- **Event window.** Two variants run: `c10ms`, the centred `[t − 5 ms, t + 5 ms)` window identical to WP2, and `t20ms`, the trailing `[t − 20 ms, t)` window of the EI-Nexus convention.
- **Map-frame candidates.** WP2 matches all registered map frames and keeps HLoc's best covisibility cluster. Because EI-Nexus costs one forward pass per pair, WP3 matches against the NetVLAD top-10 frames (NetVLAD on a count image of the same window) and pools their 2D–3D matches into one PnP.
- **Lifting to 3D.** EI-Nexus detects its own map-frame keypoints. Each is lifted to the 3D point of the nearest SfM keypoint within 3 px.

Validation so far: a test on `01_peanuts_light` with a locally built map in run4 layout localized all test queries within 1.6 cm / 2.5° for both variants. This was a code check, not a run4 result. The run4 maps for the pilot (`00_peanuts_dark`) and the full dataset still have to be run, either on the workstation or on Colab from the export made by `scripts/analysis/export_run4_wp3_inputs.py`.

## 3. Run4 evaluation scope and headline results

The saved run4 evaluation covers **16 EDS sequences** and four localization representations:

| Evaluation category | Sequences | Interpretation |
|---|---:|---|
| Full ground-truth evaluation | 11 | Primary 22-query-per-sequence evaluation |
| Partial ground-truth support | 04, 05, 12 | Supplementary evaluation used to add 12 queries per sequence |
| Absolute accuracy unavailable | 10, 15 | Localization may be run, but reliable absolute pose accuracy is not reported |

For the 11 fully evaluable sequences, the current aggregate contains 242 planned query evaluations per representation:

| Representation | Successful poses | Planned queries | Success rate |
|---|---:|---:|---:|
| RGB (`WP1_RGB`) | 238 | 242 | **98.35%** |
| E2VID (`WP2_E2VID`) | 228 | 242 | **94.21%** |
| Time surface (`WP2_time_surface`) | 217 | 242 | **89.67%** |
| Event count (`WP2_count`) | 215 | 242 | **88.84%** |

These are threshold-based pose-success rates, not generic feature-matching recall. The denominator is 11 sequences × 22 planned queries. The three partial-GT sequences and the two sequences without reliable absolute accuracy are not included in these aggregate rates.

### 3.1a Per-sequence primary evaluation status

The table below accounts for all 16 dataset sequences. Successes are shown
against the 22 planned primary queries. For sequences with partial or
unavailable ground truth, these figures must not be interpreted as equivalent
to the full-GT primary aggregate above.

| Sequence | Ground-truth status | RGB | E2VID | Time surface | Event count |
|---|---|---:|---:|---:|---:|
| `00_peanuts_dark` | Full GT | 22/22 | 22/22 | 22/22 | 22/22 |
| `01_peanuts_light` | Full GT | 21/22 | 21/22 | 20/22 | 21/22 |
| `02_rocket_earth_light` | Full GT | 20/22 | 21/22 | 19/22 | 18/22 |
| `03_rocket_earth_dark` | Full GT | 22/22 | 22/22 | 21/22 | 20/22 |
| `04_floor_loop` | Partial GT | See supplementary evaluation | See supplementary evaluation | See supplementary evaluation | See supplementary evaluation |
| `05_rpg_building` | Partial GT | 5/22 | 5/22 | 3/22 | 3/22 |
| `06_ziggy_and_fuzz` | Full GT | 22/22 | 21/22 | 21/22 | 21/22 |
| `07_ziggy_and_fuzz_hdr` | Full GT | 22/22 | 22/22 | 19/22 | 19/22 |
| `08_peanuts_running` | Full GT | 22/22 | 22/22 | 22/22 | 22/22 |
| `09_ziggy_flying_pieces` | Full GT | 22/22 | 22/22 | 22/22 | 22/22 |
| `10_office` | Absolute accuracy unavailable | N/A | N/A | N/A | N/A |
| `11_all_characters` | Full GT | 21/22 | 22/22 | 19/22 | 19/22 |
| `12_floor_eight_loop` | Partial GT | 5/22 | 5/22 | 5/22 | 5/22 |
| `13_airplane` | Full GT | 22/22 | 11/22 | 10/22 | 9/22 |
| `14_ziggy_in_the_arena` | Full GT | 22/22 | 22/22 | 22/22 | 22/22 |
| `15_apartment_day` | Absolute accuracy unavailable | N/A | N/A | N/A | N/A |

For 04, 05, and 12, the primary 22-query set has incomplete GT coverage.
Their separately selected 12-query supplementary evaluations are reported
in Section 3.1. Sequences 10 and 15 failed the reference-only alignment
quality gate and are not assigned absolute-accuracy scores.


### 3.1 Supplementary partial-GT evaluation

Across the supplementary 12-query evaluations for sequences 04, 05, and 12 (36 planned queries per representation), the recorded successful-pose totals are:

| Representation | Successful poses | Planned queries | Success rate |
|---|---:|---:|---:|
| RGB (`WP1_RGB`) | 36 | 36 | **100.00%** |
| E2VID (`WP2_E2VID`) | 35 | 36 | **97.22%** |
| Time surface (`WP2_time_surface`) | 31 | 36 | **86.11%** |
| Event count (`WP2_count`) | 29 | 36 | **80.56%** |

Treat these as supplementary partial-GT results. They should not be merged into the 11-sequence primary aggregate without clearly labelling the different query selection and ground-truth coverage.

### 3.2 Primary aggregate: pose-error outliers

The threshold-based success rates do not imply uniformly small pose errors.
Some methods return a pose that passes the configured success criterion on
most queries, while a small number of extreme errors substantially inflate
the mean and RMSE.

The aggregate error distributions reinforce this distinction:

| Representation | Position median | Position P95 | Position mean | Position RMSE | Rotation median | Rotation P95 | Rotation mean | Rotation RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB | 1.33 cm | 3.80 cm | 42.12 m | 597.48 m | 2.16° | 3.06° | 2.68° | 7.21° |
| E2VID | 2.07 cm | 9.11 cm | 2.96 cm | 4.11 cm | 2.19° | 3.06° | 2.18° | 2.30° |
| Time surface | 2.47 cm | 24.98 cm | 3.61 m | 43.89 m | 2.22° | 6.55° | 6.33° | 22.91° |
| Event count | 2.32 cm | 19.25 cm | 32.70 m | 474.84 m | 2.19° | 5.66° | 6.76° | 24.79° |

The distributions are conditional on a returned pose and valid GT. All 242
primary queries per representation had valid GT and returned poses. The
extreme RGB, time-surface, and event-count means and RMSEs are driven by
catastrophic outliers. E2VID has the most stable aggregate position-error
distribution in this evaluation, although its threshold-based success rate
is below RGB.

Examples from the per-sequence primary summaries:

| Sequence | Representation | Successful queries | Median position error | Mean position error | RMSE position error |
|---|---|---:|---:|---:|---:|
| `02_rocket_earth_light` | RGB (`WP1_RGB`) | 20/22 | 2.05 cm | 420.33 m | 1,971.39 m |
| `11_all_characters` | RGB (`WP1_RGB`) | 21/22 | 1.16 cm | 42.88 m | 201.07 m |
| `13_airplane` | Event count (`WP2_count`) | 9/22 | 11.25 cm | 335.40 m | 1,572.68 m |

These examples show that recall, median error, mean error, and RMSE describe
different aspects of performance. In particular, a good median and high
success count can coexist with catastrophic errors on a small number of
queries. The results should therefore be interpreted using per-query error
distributions and failure inspection, not success rate or median error alone.
Do not describe the aggregate as uniformly centimetre-accurate.


## 4. Hybrid mapping efficiency

The following pair counts compare the exhaustive baseline with the hybrid pair selection on the first five sequences:

| Sequence | Exhaustive pairs | Hybrid pairs | Pair reduction |
|---|---:|---:|---:|
| `00_peanuts_dark` | 21,321 | 3,114 | **85.39%** |
| `01_peanuts_light` | 42,778 | 3,863 | **90.97%** |
| `02_rocket_earth_light` | 113,050 | 7,844 | **93.06%** |
| `03_rocket_earth_dark` | 222,111 | 10,664 | **95.20%** |
| `04_floor_loop` | 1,461,195 | 23,311 | **98.40%** |

These figures demonstrate a substantial reduction in candidate map-pair processing for the five reported sequences. They do not, by themselves, establish equivalent map quality or equivalent registration coverage.

### 4.1 Map-quality caveat

Sequence `04_floor_loop` is an important exception. The exhaustive baseline registered 1,692 of 1,710 reference images and produced 28,594 3D points. The hybrid run registered substantially fewer images (244 in the current reported run). The pair reduction is therefore impressive computationally, but it comes with a serious map-coverage trade-off on this sequence. The hybrid map should not be described as equivalent to the exhaustive map.

For `01_peanuts_light`, the current run4 map summary records 1,857 RGB images, 315 registered images, 15,891 3D points, and approximately 0.584 px median reprojection error. Keep these map statistics distinct from the localization success metrics.

## 5. Failure analysis and special cases

### 5.1 Sequence 04: `04_floor_loop`

This is the clearest mapping-coverage failure case in the current hybrid evaluation. Although hybrid pair generation reduces the exhaustive pair count by 98.40%, the resulting map has far fewer registered reference images than the exhaustive baseline. Sparse coverage can reduce the number and spatial distribution of available 2D-to-3D correspondences, making localization more fragile.

The PnP diagnostic plot should be read alongside the map-registration comparison. It is evidence for diagnosing query-level localization behaviour, not proof that a single failure mechanism explains the whole sequence.

### 5.2 Sequence 05: `05_rpg_building`

The main 22-query evaluation has low threshold-based success across all representations:

| Representation | Successful queries |
|---|---:|
| RGB (`WP1_RGB`) | 5/22 |
| E2VID (`WP2_E2VID`) | 5/22 |
| Event count (`WP2_count`) | 3/22 |
| Time surface (`WP2_time_surface`) | 3/22 |

The supplementary partial-GT evaluation adds 12 queries for this sequence. Keep the main and supplementary query sets separate when discussing these results.

### 5.3 Sequence 12: `12_floor_eight_loop`

The main 22-query evaluation records 5/22 successful queries for each of the four representations. This indicates a scene/query difficulty that is not resolved simply by changing the event representation. The supplementary partial-GT queries provide additional evidence, but should remain separately identified.

### 5.4 Sequences 10 and 15

These sequences are included in the 16-sequence run4 scope, but reliable absolute pose accuracy is unavailable under the current ground-truth alignment/provenance checks. Do not report their pose errors as valid accuracy results. Their localization outputs can still be analysed descriptively, provided they are labelled as not ground-truth-evaluable.

### 5.5 Ground-truth camera-frame convention

The evaluation metadata records `released_ground_truth_frame_assumption` = `rgb_cam0` and `comparison_camera_frame` = `event_cam1`. The released `stamped_groundtruth.txt` is provisionally treated as RGB camera `cam0` ground truth and transformed to event camera `cam1` using `T_W_E = T_W_R @ inverse(T_E_R)`, where `T_E_R` is the calibrated RGB-to-event extrinsic under the project's transform convention. This is an implementation assumption, not independently verified dataset provenance. It must be disclosed in the final report and must not be presented as an unambiguous statement from the original dataset documentation.

## 5.6 Cross-representation query diagnostics

A small set of queries was inspected across representations to understand
why a returned pose can nevertheless be grossly inaccurate. These examples
are diagnostic case studies, not a representative statistical sample and
not proof of a single failure mechanism.

| Sequence / query | Representation | PnP inliers | Occupied 4x4 cells | Inlier bounding-box fraction | Position error | Rotation error |
|---|---|---:|---:|---:|---:|---:|
| `02_rocket_earth_light`, frame 2102 | RGB | 64 | 1 | 0.000 | 9,246.64 m | 36.28° |
| `02_rocket_earth_light`, frame 2102 | E2VID | 233 | 13 | 0.732 | 6.37 cm | 4.77° |
| `11_all_characters`, frame 1718 | RGB | 178 | 2 | 0.001 | 943.12 m | 100.52° |
| `11_all_characters`, frame 1718 | E2VID | 533 | 14 | 0.855 | 4.31 cm | 3.03° |
| `13_airplane`, frame 3102 | Event count | 307 | 1 | 0.001 | 7,376.51 m | 178.73° |
| `07_ziggy_and_fuzz_hdr`, frame 2999 | Time surface | 164 | 2 | 0.005 | 95.96 m | 130.33° |
| `04_floor_loop`, frame 8546 | RGB | 31 | 2 | 0.045 | 33.22 m | 85.37° |
| `04_floor_loop`, frame 8546 | Event count | 44 | 5 | 0.452 | 1.74 m | 141.74° |
| `04_floor_loop`, frame 8546 | Time surface | 48 | 4 | 0.272 | 3.11 m | 151.69° |
| `04_floor_loop`, frame 8546 | E2VID | 49 | 4 | 0.108 | 7.20 m | 108.87° |

The same RGB query in sequences 02 and 11 is localized successfully by
E2VID while RGB produces a severely inaccurate pose. In these examples,
E2VID also has more spatially distributed PnP inliers. Conversely, the
event-count query in sequence 13 has 307 PnP inliers but only one occupied
grid cell and a catastrophic pose error. This illustrates why raw
correspondence or inlier counts alone are insufficient measures of
geometric support.

The sequence 04 examples show that poor pose estimates occur across all
four representations for this inspected query. They should be considered
alongside the hybrid map's much lower registration coverage than the
exhaustive baseline. Spatial concentration is a useful diagnostic signal,
but these examples alone do not establish causation.

## 6. Diagnostic figures

The following figures are committed alongside this report. Image links are
relative to this Markdown file and should render in GitHub.

### Primary evaluation

![Primary localization success rates](../results/figures/primary_recall.png)

![Per-sequence localization success rates](../results/figures/per_sequence_recall.png)

![Absolute accuracy availability](../results/figures/absolute_accuracy_unavailable.png)

### Supplementary partial-GT evaluation

![Supplementary evaluation across 36 queries per representation](../results/figures/supplementary_36_queries.png)

### Hybrid mapping

![Hybrid map-pair reduction](../results/figures/hybrid_pair_reduction.png)

![Hybrid map statistics](../results/figures/hybrid_map_statistics.png)

![Partial coverage comparison](../results/figures/partial_coverage_fixed22.png)

### Query-level PnP diagnostics

![PnP diagnostics — 04 floor loop](images/04_floor_loop_pnp_diagnostics.png)

![PnP diagnostics — 05 RPG building](images/05_rpg_building_pnp_diagnostics.png)

![PnP diagnostics — 12 floor eight loop](images/12_floor_eight_loop_pnp_diagnostics.png)

The PnP plots are diagnostic evidence, not proof that one failure mechanism
explains an entire sequence. Interpret them alongside map registration,
correspondence counts, inlier statistics, and per-query pose errors.

## 7. Limitations and interpretation

1. **Mapping efficiency is not map equivalence.** Pair-count reductions do not guarantee comparable registered-image coverage, point-cloud density, or localization robustness. Sequence 04 demonstrates this clearly.
2. **Ground-truth coverage is uneven.** The primary aggregate includes only 11 fully evaluable sequences. Sequences 04, 05, and 12 have partial support; 10 and 15 do not currently support reliable absolute accuracy.
3. **Camera-frame provenance remains an assumption.** The cam0-to-cam1 conversion convention must be disclosed.
4. **WP3 has no run4 results yet.** The implementation is complete and was tested end to end on a locally built map, but has not yet been run on the run4 maps.
5. **Representation protocols differ.** WP2 uses centred 10 ms windows. WP3 reports a centred 10 ms variant (same window as WP2) and a trailing 20 ms variant (EI-Nexus convention). It also matches only NetVLAD top-10 candidates and pools them into one PnP. These differences must be stated alongside any comparison.
6. **The report is provisional.** Recompute headline numbers from the canonical JSON/CSV outputs before final submission and record the exact script version and run metadata.

## 8. Remaining work

### Priority 1 — Run WP3 on run4

Implemented in the notebook: the run4 map and metadata are loaded read-only, events are read from HDF5, retrieval, EI-Nexus matching, 3D lifting, PnP, the run4-equivalent evaluation, per-query diagnostics, resumable execution and aggregate tables are in place, and GT categories and the camera-frame assumption are carried through. Still to do:

- On the workstation: run `scripts/analysis/export_run4_wp3_inputs.py` and share `run4_wp3_inputs.tar.gz` (needed only for running on the Mac or Colab).
- Run the pilot on `00_peanuts_dark` (`RUN_WP3_EXPERIMENT = True`) and inspect the test match and per-query table.
- Run all 16 sequences (`RUN_WP3_FULL = True`, CUDA recommended; roughly 1–3 s per query–candidate pair).
- Decide whether the NetVLAD top-10 candidate set is kept, or whether a run with all registered frames is needed for a like-for-like comparison with WP2.

### Priority 2 — Strengthen WP4 failure analysis

- Compare hybrid and exhaustive maps for registration coverage, point count, spatial distribution, and reprojection quality.
- Investigate the low hybrid registration count on `04_floor_loop`.
- Inspect per-query 2D-to-3D correspondence counts, PnP inliers, inlier ratios, and pose errors.
- Separate retrieval failures, matching failures, 2D-to-3D lifting failures, PnP failures, and inaccurate accepted poses.
- Keep partial-GT and unavailable-GT sequences visibly separate from the primary aggregate.

### Priority 3 — Reproducibility and report cleanup

- Recompute all aggregate metrics from the canonical run4 outputs.
- Record the exact repository commit, configuration, and input/output paths for each reported result.
- Keep the report's figures in tracked repository locations (`results/figures/` and `docs/images/`) and verify all relative Markdown links before publishing.
- Check that no dataset archives, extracted data, model checkpoints, large generated outputs, or notebook checkpoints are staged.
- Run the notebook validator and relevant unit tests after integration changes.
- Update the final paper/report only after WP3 scope and the final evaluation protocol are settled.

## 9. Canonical result locations

Canonical run4 root:

`/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run4/`

Relevant outputs include:

- `orchestrator/hybrid_dataset_suite/pose_accuracy_all_sequences.json` — primary aggregate pose-accuracy data.
- `supplementary_queries_v1/` — supplementary query evaluation for partial-GT sequences.
- `supplementary_queries_v1/diagnostics/` — PnP diagnostic figures for sequences 04, 05, and 12.
- Per-sequence run directories under `runs/<sequence>/hybrid_auto_v1/` — mapping and localization artifacts.

The canonical run4 outputs are local experiment data and are not expected to be committed to Git.

## 10. Current overall status

| Work package | Status |
|---|---|
| WP1 — RGB mapping | Hybrid mapping evaluated; pair reduction established for 00–04; map-coverage caveat on 04 remains important |
| WP2 — Event representations and localization | Run4 primary and supplementary evaluations available, subject to GT scope and camera-frame caveat |
| WP3 — EI-Nexus experiment | Implemented on the run4 protocol and tested on a local map; pilot and full run4 evaluation pending |
| WP4 — Failure analysis | Useful diagnostics and special-case analysis available; deeper map-coverage and per-query attribution remain |

**Bottom line:** The current results support a strong reduction in map-pair processing and high threshold-based localization success on the 11 fully evaluable primary sequences, especially for RGB and E2VID. However, catastrophic per-query pose-error outliers mean these success rates must not be interpreted as uniformly accurate localization. The `04_floor_loop` registration deficit is also a material map-coverage limitation. WP3 is implemented with explicit event-window and ground-truth conventions; its run4 pilot and full evaluation are still pending.
