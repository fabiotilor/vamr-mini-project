# WP3 · EI-Nexus on all EDS sequences 00–15 (with window sweep)

EI-Nexus (pretrained `MVSEC_EI_SP_LG_ft_Stage2`, commit 292d8fd), run with the repository's WP3 code in
`notebook/vamr_pipeline.ipynb` (original WP3 protocol: NetVLAD top-10 from a count image of the same
window, 3 px lifting to SfM keypoints, one pooled PnP-RANSAC at 12 px, seed 42).

- **Maps:** our own run4-identical builds (`run_own_half.sh`, Fabio's run4 procedure and settings).
  00–08 are from the earlier build; 09–15 were built for this run. They are **not** Fabio's maps.
- **Windows:** `t5ms`, `t10ms`, `t20ms`, `t50ms`, `t100ms` = trailing `[t-L, t)`; `c10ms` = centred `[t-5 ms, t+5 ms)`.
  The window also sets the retrieval image.
- **Ground truth:** run4 conventions (released poses = rgb_cam0, `T_W_E = T_W_R inv(T_E_R)`,
  reference-only Sim(3) and quality gate). 10 and 15 fail the gate; 04, 05 and 12 have partial GT.
- **Machine:** RTX 3070 (pop-os), 2026-12-17/18. The job scripts are `report/analysis/einexus_00_15.sh` and `einexus_sweep.sh`.
  `vamr_pipeline_sweep.ipynb` is the notebook copy used for the sweep (only `WP3_VARIANTS` extended).

## Layout

`primary/<sequence>/<window>/`
- `per_query_results.csv`: one row per query, in the same columns as run4's `absolute_pose_evaluation_v1/per_query_results.csv`
  (errors and `success_0p10m_5deg` **without** the rotation-offset correction)
- `method_summary.csv`: per-sequence summary
- `localization_results.txt`: raw poses, HLoc format (`name qw qx qy qz tx ty tz`, cam_from_world, map coordinates)
- `retrieval_pairs.txt`: the 10 retrieved map images per query
- `config.json`: the exact configuration of the run

`aggregate/`: the notebook's summary tables.

## Numbers used in the report

`report/analysis/einexus_full_evaluate.py` re-scores the raw poses like the rest of the report (reference-only
Sim(3), gate and rotation-offset correction). It writes `report/analysis/out/einexus_full_*.csv`, Table 4 and
Fig. 4 (`report/figures/einexus_window_sweep.pdf`). It needs the maps, which are too large for git
(`own_maps_00_15.tar.gz`, 107 MB, on the GPU machine under `~/vamr_data/share/`), unpacked to `data/einexus_00_15/maps/`.

Success at 10 cm / 5° after the offset correction, 11 full-GT sequences (242 queries):

| t5 | t10 | t20 | t50 | t100 | c10 |
|---|---|---|---|---|---|
| 128 | 175 | **190** | 170 | 137 | 163 |
