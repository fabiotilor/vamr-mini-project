# Provenance of the report results (answers to TODO_LUCA.md)

State: 2026-12-31. GPU machine: RTX 3070 (8 GB), Ryzen 5 3600, driver 595.104.02. Paths with `~` are on that machine.

| TODO | Answer |
|---|---|
| 1.1 EI-Nexus checkpoint | `~/.cache/torch/hub/ei-nexus/MVSEC_EI_SP_LG_ft_Stage2.pth`, 57,996,358 bytes, SHA-256 `e9896adcc2e3e5342a2fa2c8505edcd6dab1edbe6240612a5589a4c855d15e98`. Code: github.com/ZhonghuaYi/EI-Nexus_official at `292d8fd`; config `configs/model/SP_LG.yaml`, SHA-256 `de4d542768bbd45a11765b56cea2ab0d07187d4e65df7adc596f69a1eb3e799c`. |
| 1.2 WP2 sweep used in the report | `~/vamr_data/wp2_sweep_harmonized_00_15/` (3.3 GB, 5,280 event images). `per_query_results.csv` SHA-256 `268f70e8128c49ae61c3e383902817354ab006ad2925b7e30db49c7a9ab5bf28`, 5,632 rows. **The sweep on the DATA drive (`wp2_event_window_sweep_trailing_..._cam1`) is a different run on different maps and is not the source of the report.** The images for Figs. 1 and 6 are in `analysis/figure_inputs/`. |
| 1.3 EDS archives | No complete set of the original archives is kept: `run_own_half.sh` deletes each archive after extraction, and the GPU machine has only the extracted sequences. No archive hashes are provided. The archives can be downloaded again from the EDS website. |
| 2.0 EI-Nexus results | `results/wp3_einexus_00_15/`: 484 files, 3.5 MB. All 480 files under `primary/` are identical (SHA-256) to the originals in `~/vamr_data/wp3_einexus_00_15/primary/`. |
| 2.0b Sequence profiles | `docs/eds_sequence_profiles.csv`, commit `f968e77`, on branch `luca`. |
| 2.1 Sweep vs. export | `analysis/out/wp2_sweep_queries.csv` is regenerated from the file above by `wp2_sweep_export.py`. Event counts equal those of the EI-Nexus run for all queries and windows. |
| 2.2 EI-Nexus run | Run on 17-18 December 2026. The run itself did not record a git commit; the git log of the GPU machine shows that its checkout stayed at `f968e77` from 15 December on. The notebook that was run is `results/wp3_einexus_00_15/vamr_pipeline_sweep.ipynb` (it differs from the committed one). Windows and settings are in each `config.json`, logs in `~/vamr_jobs/einexus_*.log`. |
| 2.3 run5 | Not used in the report since 2026-12-20. |
| 4.3 WP1/WP2 code | Sweep code of commit `6a5e609`, unchanged, called by `analysis/wp2_sweep_harmonized.py` (paths, maps, model caching). |
| 5 Cross-sequence test | Done with the existing maps and without `run_cross_sequence_evaluation.py`, which builds new maps and has no EI-Nexus. World frame: each map is aligned to its own GT with reference images only (no queries); the 3D points of light and dark map then agree to 1.7-2.1 cm (median nearest neighbour, `analysis/out/cross_world_alignment.csv`), so both use one frame and the transform is the identity. Code: `analysis/cross_sequence_*`. |

**Known issue of the GPU machine.** `events.h5` of 07 was read incorrectly several times (HDF5 decompression errors) because of a corrupted copy in the RAM cache; the file on disk is intact (SHA-256 `3c6befc8a018c9c6a5b8e59c58466ca4f54d9b38a73a9c39a62134ffc6c86664`). Affected runs stopped with an error and were repeated.
