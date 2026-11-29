# WP2 scope, specification, and dataset audit

## Specification status

The original VAMR mini-project assignment/project description was not found in the workspace or the nearby course-assignment directory during this audit. Therefore the exact WP2 requirements and whether E2VID is mandatory cannot be independently established from primary project documentation here. `WP2.6_FAILURE_ANALYSIS.md` says the prior project description requires pretrained E2VID, but the cited source is absent; treat that as a strong lead to verify against the course handout before claiming specification compliance.

| Requirement area | Evidence in this checkout | Status |
|---|---|---|
| Event data windows and representations | `build_event_representations.py` creates polarity-agnostic count images and last-event time surfaces with ±5 ms windows; `visualize_event_rgb.py` creates polarity-coded composites | Implemented for selected frames |
| Event features and RGB map matches | Saved SuperPoint features, LightGlue matches, HLoc inputs/outputs | Implemented for four event queries |
| Retrieval | Event runner pairs queries against all 293 common-map images | Exhaustive reference matching; no validated event retrieval stage |
| Pose estimation | HLoc/PyCOLMAP PnP/RANSAC, 12 px threshold | Implemented; late queries are false localizations |
| Ground-truth evaluation | `evaluate_event_localization.py`; GT interpolation, map-only Sim(3), calibrated camera-0-to-camera-1 transform | Implemented for two event timestamps and RGB controls |
| Failure analysis | `WP2.6_FAILURE_ANALYSIS.md`, diagnostic CSVs and text under the sequence output folder | Implemented for saved queries |
| Rerun visualization | `scripts/analysis/visualize_wp2_rerun.py` and `wp26_diagnostics/wp2_queries.rrd` | Created for four event images, two RGB controls, common map, and saved poses; launch command in `docs/TEAM_HANDOFF.md` |
| E2VID | No source, dependency, checkpoint, reconstructed intensity images, or E2VID localization output found | Unresolved pending assignment source; prior report says required |

Do not describe the full WP2 as complete until the assignment is located and E2VID status is resolved. No E2VID code, weights, or experiment were added in this handoff pass.

## Dataset inventory

The local `data/` root contains five archives:

| Sequence | Local state | Extracted state / known evidence |
|---|---|---|
| 00 peanuts dark | `00_peanuts_dark.tgz` (~1.02 GB) | No extracted sequence directory observed |
| 01 peanuts light | `01_peanuts_light.tgz` (~1.82 GB) | Extracted, ~2.5 GB; includes events, RGB images, timestamps, ground truth, event-camera calibration, maps, and experiments |
| 02 rocket earth light | `02_rocket_earth_light.tgz` (~2.66 GB) | Archive present; not extracted |
| 03 rocket earth dark | `03_rocket_earth_dark.tgz` (~2.97 GB) | Archive present; not extracted |
| 08 peanuts running | `08_peanuts_running.tgz` (~5.09 GB) | Archive present; not extracted |

Archives were not extracted. Archive member listing for the multi-gigabyte compressed files was prohibitively slow in this environment, so completeness of each archive cannot be confirmed from its contents. File presence and archive byte size alone do not establish that a download is complete. No local calibration or GT for the unextracted sequences was independently verified.

The only sequence used in saved event localization is `01_peanuts_light`. The scripts and experiment paths hard-code that directory extensively, so current experiment code is sequence-specific. Its calibration includes RGB camera `cam0`, event camera `cam1`, and the transform `T_cn_cnm1`; event and RGB queries use the same underlying Peanuts scene and subject.

## Coverage and representativeness

Existing event evaluation uses two timestamps (500 and 1770), with count image and time surface for each. At frame 500, both event variants localize with errors of 20.0–35.9 mm and 2.32°. At frame 1770, they produce false poses with errors of 2.38 m / 46.96° and 18.99 m / 173.80°. The RGB controls localize both timestamps accurately (36.3 mm / 3.82° and 25.2 mm / 4.73°). The current evidence supports a within-sequence early/late failure analysis only.

A minimal defensible extension should add at least one non-Peanuts sequence with a distinct visual scene, such as `02_rocket_earth_light`, and retain a Peanuts illumination contrast (`00_peanuts_dark`) or motion contrast (`08_peanuts_running`). Before extracting, inspect the assignment scope, confirm each archive, inspect its manifest and calibration/GT availability, and estimate disk needs. For the non-Peanuts scene, 02 is the most direct content-diversity candidate; 03 adds a lighting contrast in the same Rocket Earth scene. This is a recommendation, not an action taken. If WP2 explicitly demands cross-sequence results, the minimum additional dataset work is to confirm and extract one such sequence and run a small fixed query set with suitable RGB map, calibration, and ground truth—not a full-dataset sweep.

## Scientific interpretation

Supported: the current SuperPoint/LightGlue + common RGB map baseline can localize two early queries in `01_peanuts_light`, and fails on two later event queries despite accurate RGB controls. Event cross-modal matching produces fewer unique inlier query points and can yield spatially concentrated false poses.

Unsupported: general event-camera localization performance; general superiority of count images or time surfaces; performance across subjects, lighting conditions, scene types, or motion patterns; successful event retrieval; or complete WP2 compliance while E2VID is unresolved.
