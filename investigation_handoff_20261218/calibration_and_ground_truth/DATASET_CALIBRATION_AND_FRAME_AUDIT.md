> **Current evaluation decision (2026-12-13):** Released EDS poses are provisionally assumed to be RGB cam0 (`T_W_R`) and are converted once to event cam1 (`T_W_E`) with official `T_E_R` before event-camera absolute pose comparison. This is an explicit project evaluation assumption, not verified dataset provenance; the publication and inspected calibration files do not identify cam0 versus cam1. The site hand-eye transform is already present in released GT and is not reapplied. See `docs/ABSOLUTE_POSE_EVALUATION.md` for current code, gap policy, and metrics. Any numerical results in this document produced under an earlier event-frame interpretation are historical and are not validated under the current assumption until reevaluated.

# EDS calibration and coordinate-frame audit

## Evidence inspected

The four calibration result archives were downloaded from the official [EDS dataset page](https://rpg.ifi.uzh.ch/eds.html) and inspected in place under `data/official_calibration/` (no extraction required). Their SHA-256 hashes are recorded in [DATASET_EVALUATION_INVENTORY.md](DATASET_EVALUATION_INVENTORY.md). The sequence archive member inventories show no per-sequence calibration file.

- **`00_calib_results.zip`**: README says this calibration was used during recording and “All sequences work with this calibration values.” It identifies cam0 as `/cam0/image_raw` (RGB) and cam1 as `/cam1/image_raw` (event). Results provide the camera intrinsics/distortion and baseline `T_1_0`.
- **`01_calib_results.zip`**: README says its camera calibration results are essentially the same as 00 (no large difference); it adds IMU calibration and describes camera-to-IMU estimates. It is not needed for the monocular RGB/event localization camera extrinsic.
- **`02_hand_eye_vrpn_results.zip`**: README identifies the hand-eye calibration for the RPG Flying room VRPN/OptiTrack setup, and says released dataset ground truth already has it applied.
- **`03_hand_eye_vicon_results.zip`**: README identifies the hand-eye calibration for the RPG Drone Arena Vicon setup, and likewise says released GT already has it applied.

The official CVPR paper describes the capture system as OptiTrack in the RPG Flying room and Vicon in the RPG Drone Arena. It also describes GT as camera-frame poses with the marker-to-camera transform applied. These statements do not identify cam0 versus cam1. The project now explicitly assumes cam0 for evaluation; that choice is not independently verified provenance. [Official EDS paper](https://rpg.ifi.uzh.ch/docs/CVPR22_Hidalgo.pdf)

## Camera transforms

Use `T_A_B` to mean a transform that maps coordinates from B into A. The calibration gives `T_event_rgb = T_1_0`:

```text
R_event_rgb =
[[ 0.9998964431, -0.0020335804, -0.0142466721],
 [ 0.0017030250,  0.9997299470, -0.0231761239],
 [ 0.0142899552,  0.0231494614,  0.9996298813]]
t_event_rgb = [-0.0001123861, -0.0005981481, -0.0044166816] m
```

Current project policy assumes released GT is `T_W_R` and derives event GT as `T_W_E = T_W_R @ inverse(T_E_R)`. Older conditional hypotheses and any results produced from them are historical until reevaluated under this policy.

The official hand-eye transforms describe how mocap poses were converted into camera poses before release. Since their READMEs explicitly say the archive GT already includes this transform, do not multiply either hand-eye transform into the released GT a second time. The selected site is useful for provenance/interpretation only.

## Sequence-level provenance status

| Sequence | Capture-site / hand-eye evidence | GT camera frame | Evaluation implication |
|---|---|---|---|
| `00_peanuts_dark` | Peanuts scene; likely same Flying-room setup as `01`, but no per-sequence source file confirms this. Site hand-eye is already applied. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate under disclosed assumption only if reference alignment and gap-safe GT gates pass. |
| `01_peanuts_light` | VRPN hand-eye is documented as already applied. | Provenance unresolved; policy assumes released `rgb_cam0`. | Previous event-frame results are historical and require reevaluation. |
| `02_rocket_earth_light` | Unknown from current files. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `03_rocket_earth_dark` | Unknown from current files. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `04_floor_loop` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Long GT gaps and failed alignment quality may make evaluation unavailable. |
| `05_rpg_building` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only for supported timestamps and valid reference alignment. |
| `06_ziggy_and_fuzz` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `07_ziggy_and_fuzz_hdr` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `08_peanuts_running` | Peanuts scene may be Flying-room/VRPN, but this is not established from inspected per-sequence files. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `09_ziggy_flying_pieces` | Unknown; name alone is not site evidence. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `10_office` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Validate event stream integrity, GT support and reference alignment before reporting WP2. |
| `11_all_characters` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `12_floor_eight_loop` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only for supported timestamps and valid reference alignment. |
| `13_airplane` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Evaluate only if GT support and reference alignment gates pass. |
| `14_ziggy_in_the_arena` | Likely Vicon because the sequence identifies the arena; confirm from archive metadata/trajectory provenance. | Provenance unresolved; policy assumes released `rgb_cam0`. | Never reapply site hand-eye; use the disclosed cam0 assumption and validation gates. |
| `15_apartment_day` | Unknown. | Provenance unresolved; policy assumes released `rgb_cam0`. | Determine continuous GT support; reject unsupported intervals. |

“Unknown” is intentional: archive member listings only show filenames and sizes; they cannot establish trajectory source, frame, GT completeness, timestamp support, or transform application. No sequence is excluded solely based on that uncertainty; it remains pending audit.

## Required frame-validation procedure before errors

For each extracted sequence, retain provenance as unresolved unless primary sources identify the target camera. Evaluation follows the explicit project cam0 assumption:

1. Parse integer RGB timestamps, HDF5 integer event timestamps, and GT timestamps. Confirm monotonicity, valid coordinate/quaternion values, exact image-to-timestamp indexing, and overlap. For event queries, require the complete half-open `[t-5000, t+5000)` window inside the event interval and GT bracketing without extrapolation.
2. Parse official cam0/cam1 intrinsics and `T_event_rgb`; verify 640×480 dimensions against image headers. Do not copy 01's numeric pose-frame conclusion as evidence for another sequence.
3. Build a candidate RGB map with held-out queries absent. Fit Sim(3) only from valid registered references; never fit using held-out query poses. Record alignment parameters and quality.
4. Interpolate assumed `T_W_R` with SLERP and the three-times-median gap bound; reject extrapolation, duplicate/nonmonotonic timestamps and large gaps.
5. Convert GT once with `T_W_E=T_W_R inverse(T_E_R)`. Convert aligned WP1 RGB estimates once to event cam1; compare WP2 event estimates directly. Count invalid queries as rejected and omit them only from error statistics, never from the planned-query denominator.

The prior paragraph about extraction/storage constraints was a historical snapshot and is not a current dataset-status statement. The official `01_calib` IMU report does not identify whether released GT is cam0 versus cam1. The project evaluation convention remains an assumption until source provenance is obtained.
