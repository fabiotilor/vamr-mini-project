> **Current evaluation decision (2026-12-13):** Released EDS poses are provisionally assumed to be RGB cam0 (`T_W_R`) and are converted once to event cam1 (`T_W_E`) with official `T_E_R` before event-camera absolute pose comparison. This is an explicit project evaluation assumption, not verified dataset provenance; the publication and inspected calibration files do not identify cam0 versus cam1. The site hand-eye transform is already present in released GT and is not reapplied. See `docs/ABSOLUTE_POSE_EVALUATION.md` for current code, gap policy, and metrics. Any numerical results in this document produced under an earlier event-frame interpretation are historical and are not validated under the current assumption until reevaluated.

# Dataset evaluation inventory

## Inspection status

This inventory records the files available in the workspace on 2026-12-04. All 16 official EDS sequence archives are present under `data/`. Every archive has now been member-listed without extraction; see the [storage and archive inventory](DATASET_STORAGE_AND_ARCHIVE_INVENTORY.md) and [`archive_inventory.csv`](../results/dataset_evaluation_v1/archive_inventory.csv). Only `01_peanuts_light` is extracted in the workspace; its full tree is 6.7 GB. The archives total 56.83 GiB and their file payloads total 66.53 GiB. The workspace filesystem has 5.4 GB free. The other 15 archives were not extracted. Archive-level file presence and sizes are known, while HDF5 shapes, image dimensions, timestamp ranges, temporal overlap, and GT contents remain uninspected for those sequences.

The official EDS page lists the sequence archives and separate calibration downloads (`00_calib`, `01_calib`, `02_hand_eye_vrpn`, and `03_hand_eye_vicon`). All four official result archives have now been downloaded to `data/official_calibration/` and their contents inspected. The `00_calib` README states that its camera calibration was used during recording and that all sequences use those values; the `01_calib` README says its camera results are essentially the same and adds IMU calibration. The two hand-eye READMEs identify VRPN/OptiTrack (RPG Flying room) and Vicon (RPG Drone Arena), respectively, and both say dataset ground truth already has that transformation applied. The exact capture system per unevaluated sequence and its camera-frame ground-truth interpretation still need sequence-specific evidence. The official page is [EDS dataset and calibration downloads](https://rpg.ifi.uzh.ch/eds.html).

## Per-sequence status

`WP1` and `WP2` evaluability below require validated calibration, temporal overlap, and a held-out/map protocol. “Archive only” is not evaluable. The input archives use the official archive names listed in the EDS download page.

| Sequence | Archive | Extracted | RGB / events / GT | Calibration and frame | WP1 | WP2 | Status / reason |
|---|---:|---:|---|---|---|---|---|
| `00_peanuts_dark` | Yes, 975 MB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `01_peanuts_light` | Yes, 1.7 GB | Yes | 1,857 RGB frames; event stream has 340,799,965 events; 3,608 GT poses | `eds_calib.yaml`; cam0 RGB and cam1 event. The current policy assumes released GT is cam0 and derives cam1 via inverse `T_E_R`. The earlier event-frame report and its metrics are historical pending reevaluation. VRPN hand-eye is already applied and is not applied again. | Historical saved 22-query leaveout protocol; reevaluate under current convention | Historical WP2 outputs; reevaluate under current convention | Existing mapping/localization artifacts are retained. RGB resolution is 640×480. |
| `02_rocket_earth_light` | Yes, 2.5 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `03_rocket_earth_dark` | Yes, 2.8 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `04_floor_loop` | Yes, 6.5 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; compressed archive alone exceeds current free space. |
| `05_rpg_building` | Yes, 7.0 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; compressed archive alone exceeds current free space. |
| `06_ziggy_and_fuzz` | Yes, 2.6 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `07_ziggy_and_fuzz_hdr` | Yes, 3.9 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `08_peanuts_running` | Yes, 4.8 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `09_ziggy_flying_pieces` | Yes, 1.1 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `10_office` | Yes, 1.6 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `11_all_characters` | Yes, 3.8 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `12_floor_eight_loop` | Yes, 8.8 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; compressed archive alone exceeds current free space. |
| `13_airplane` | Yes, 4.8 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `14_ziggy_in_the_arena` | Yes, 2.1 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |
| `15_apartment_day` | Yes, 2.5 GB | No | Unknown | Not inspected | Not established | Not established | Archive only; insufficient free space to stage and evaluate safely. |

## Verified `01_peanuts_light` input details

- RGB: 1,857 PNG frames, 640×480, with 1,857 integer-microsecond timestamps.
- Events: `events.h5` contains `p`, `t`, `x`, and `y`; `t` is int64 and has 340,799,965 entries. Event time range is 1644768486490672–1644768510490671 µs.
- Ground truth: `stamped_groundtruth.txt`, 3,608 rows, timestamps in seconds, position and quaternion columns; range is 1644768486494025–1644768511244022 µs.
- RGB timestamps range from 1644768486494742 to 1644768511249742 µs. GT starts 717 µs after the first RGB timestamp and ends 5,720 µs before the last; RGB endpoints therefore require extrapolation if evaluated. The event stream ends 759,071 µs before the last RGB timestamp, so timestamps outside the event range are not WP2 eligible. All 22 saved common queries are interior timestamps with valid interpolated GT and 10 ms event windows.
- Calibration: `eds_calib.yaml` defines cam0 as RGB and cam1 as event. `cam1.T_cn_cnm1` is used as `T_event_rgb` under the convention `T_A_B` maps coordinates from B into A.
- Existing map: common RGB reconstruction with 293 registered images and 7,350 3D points, documented in the corrected pose evaluation.
- Existing query holdout: 22 queries, checked absent from the 293-image WP2 map and held out by the saved WP1 leaveout maps. This preserves the established experiment but is not a dataset-wide five-fold temporal holdout.

## Calibration evidence and limitations

The calibration archives in `data/official_calibration/` were downloaded from the official links on [rpg.ifi.uzh.ch/eds.html](https://rpg.ifi.uzh.ch/eds.html). SHA-256 checksums:

| File | SHA-256 |
|---|---|
| `00_calib_results.zip` | `6a62a8aec40e4f333f1230e5995b14d6f280872af11e3f630b0a97fa627336df` |
| `01_calib_results.zip` | `c2579de6179a807095625fc2d7d8ae5fd7637acfee717e23473f8dfa528850e5` |
| `02_hand_eye_vrpn_results.zip` | `a562726b7c4157d855b790b0f0a9c0a9ca19b1a60edaa0215ee4453c6008dfd8` |
| `03_hand_eye_vicon_results.zip` | `04b8f2d119c87d1187eae3a95c4a08e9e2867412bcf5bbdab6a9e133df2ff0c9` |

`00_calib_results.zip` contains `camchain-...yaml`, `camera.txt`, the cam0/cam1 hand-eye input files, README, results text, and calibration PDF. Its README says this is the camera calibration used during data recording and that all sequences use these values. It identifies cam0 as RGB and cam1 as event; the results give the RGB/event baseline `T_1_0`. The 01 calibration results say their camera results are essentially the same (no large difference) and add camera-to-IMU calibration.

`02_hand_eye_vrpn_results.zip` says it applies to the RPG Flying room VRPN/OptiTrack setup and the released ground-truth poses already include it. `03_hand_eye_vicon_results.zip` says the same for the RPG Drone Arena Vicon setup. Thus these transforms must not be reapplied to released GT. The official paper states the capture system depends on scene, but the sequence-to-room assignment is not identified in the extracted `01_peanuts_light` directory for the other 15 sequences. It remains unverified per sequence here.

The project’s `CORRECTED_POSE_EVALUATION.md` presents alignment evidence for interpreting `01_peanuts_light` GT as event-camera (`cam1`) poses. It explicitly calls the sensor-frame designation evidence-supported rather than directly named by the official README. The experiment's event estimates were compared directly with supplied GT, while RGB GT was derived via the cam0/cam1 extrinsic. That sequence-specific alignment check has not been performed for the other sequences.

To complete this inventory, first obtain enough scratch/output storage to safely stage one sequence at a time and fetch the applicable official calibration result files. For each archive, inspect RGB image dimensions and counts, integer event timestamp/event counts, GT timestamp ranges, event/RGB/GT overlap, and the sequence-specific calibration and hand-eye provenance before assigning evaluability.

## Machine-readable file

`results/dataset_evaluation_v1/dataset_inventory.csv` contains the same 16-sequence status in machine-readable form. Empty data-statistic fields mean “not inspected”, not zero.
