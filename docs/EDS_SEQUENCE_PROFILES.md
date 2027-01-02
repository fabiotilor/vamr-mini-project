# EDS Sequence Profiles

Condition labels for the 16 [EDS](https://rpg.ifi.uzh.ch/eds.html) sequences, for choosing robustness tests. EDS publishes no condition labels beyond the sequence names, so these are measured from the official rosbags.

All measurements are in [eds_sequence_profiles.csv](eds_sequence_profiles.csv). To regenerate (about 1 GB of transfer, 2 minutes):

```bash
python scripts/analysis/profile_eds_sequences.py --out docs/eds_sequence_profiles.csv
```

## Profiles

Times are seconds from the first frame. "Fast part" lists when the camera rotates quickly.

| Sequence | Light | Motion | Fast part (s) | Median brightness (0–255) | Rotation p95 (°/s) | Events (M/s) | Ground truth | Other |
|---|---|---|---|---|---|---|---|---|
| `00_peanuts_dark` | **Low light + HDR** | Mostly calm | 12–13 | 13 | 128 | 17.6 | Full | Low texture, only 14 s |
| `01_peanuts_light` | Normal | **Fast burst** | 20–23 | 31 | 169 | 13.8 | Full | Current baseline |
| `02_rocket_earth_light` | Normal | **Fast** | 21–22, 26–31 | 38 | 265 | 20.1 | Full | Highest event rate |
| `03_rocket_earth_dark` | **Low light + HDR** | **Fast burst** | 30–38 | 12 | 142 | 14.3 | Full | Same objects as 02 |
| `04_floor_loop` | Dim, bright windows | Walking | 83–87 | 30 | 105 | 8.3 | **18%** | Corridor, low texture |
| `05_rpg_building` | Mixed | Walking | – | 79 | 55 | 1.9 | **19%** | Blank walls, garage |
| `06_ziggy_and_fuzz` | Normal | **Fast burst** | 24–34 | 57 | 267 | 8.6 | Full | Large motion blur |
| `07_ziggy_and_fuzz_hdr` | **HDR, dim** | **Fast** | 26–29, 35–44, 56–58 | 29 | 256 | 11.6 | Full | Low texture, spotlight glare |
| `08_peanuts_running` | Normal | **Fast** | 27–35, 48–59 | 50 | 181 | 14.0 | Full | Highest speed (2.3 m/s p95) |
| `09_ziggy_flying_pieces` | Normal | Calm | – | 34 | 50 | 6.6 | Full | **Moving objects** |
| `10_office` | Mixed, bright windows | Calm | – | 72 | 63 | 8.3 | **32%** | People in view |
| `11_all_characters` | Bright | **Fast** | 16–22, 30–50 | 112 | 205 | 10.7 | Full | Longest fast part |
| `12_floor_eight_loop` | Mixed, bright windows | Walking | – | 52 | 48 | 5.1 | **18%** | Corridors |
| `13_airplane` | Normal | Calm rotation, 1.5 m/s | – | 74 | 43 | 8.6 | Full | Large hangar, reflective floor |
| `14_ziggy_in_the_arena` | Normal | Calm | – | 82 | 55 | 3.7 | Full | Plain, reflective floor |
| `15_apartment_day` | Bright, bright windows | Calm | – | 120 | 42 | 2.9 | **18%** | Several rooms |

## Label definitions

- **Low light:** median brightness below 20. In both sequences more than 70% of pixels are nearly black (grey value below 16).
- **Fast:** median rotation rate above 100°/s in a 1 s window. Windows up to 2 s apart are merged.
- **Ground truth:** share of the sequence that has poses. Where partial, poses exist only near the start and end.
- **Judged by eye:** HDR, mixed or window light, walking, moving objects, and scene descriptions, using sampled frames and the sequence names.

## Using these for evaluation

- `01_peanuts_light` is calm until 20 s and then shakes hard. Report calm and fast queries separately.
- 06, 08 and 11 allow a motion test within one sequence: map from the calm part, query the fast part.
- 04, 05, 10, 12 and 15 cannot give pose errors in the middle of the sequence.

Suggested robustness set (a proposal, not yet run through the pipeline):

| Condition | Sequence |
|---|---|
| Baseline | 01, before 20 s |
| Low light | 03, before 30 s (compare with 02, before 21 s) |
| Fast motion | 08 or 11 |
| HDR | 07, before 26 s, which keeps fast motion out of it |
| Moving objects | 09 |
| Large scene | 13 |

## Limits

- Brightness, texture (SIFT keypoints) and optical flow come from 30 frame pairs per sequence. Rotation and ground-truth coverage use all messages.
- Event counts are estimated from bag chunk sizes. For 01 the estimate is 342.2 M against 340.8 M in the extracted `events.h5`.
- Brightness also depends on camera exposure, which was not checked.
- Linear speed in the CSV covers only the parts with ground truth.
