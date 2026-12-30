# Luca report TODO and unresolved-item inventory

The report source/PDF are included under `report_todo_inventory/`; extracted report text is `report_todo_inventory/luca_report.txt`. TODOs below are verbatim or close paraphrases from the Luca source; line/page locations are report source sections/pages.

| Item | Evidence/status | Required report-author action |
|---|---|---|
| Author names `[TODO: author names]` | Still missing from report source | Confirm authors/affiliations. |
| Add shared protocol 06–08 | Run5 covers 00–15 with four current methods; it uses different frame assumption/protocol/version than Luca shared protocol | Decide whether run5 replaces shared section and reconcile method and GT convention before updating. |
| State map registration for 00–03 | Report contains placeholder `[TODO: state the ma-` and truncated continuation | Recover complete intended sentence from source and verify map registration counts against chosen run. |
| Clean timing pass on idle GPU | Luca TODO in timing discussion | Obtain comparable idle-GPU measurements on identified machine, with stages and warm-up defined. |
| Add 06/07 to shared protocol | Run5 reports these sequences, but not as Luca's shared protocol | Recompute/describe only after protocol compatibility assessed. |
| Re-test motion split with 06–08 | Run5 includes all sequences but its fixed 10 ms protocol and frame assumption differ | Define motion bins and repeat inference under one specified protocol. |
| Mapper-seed spread | Run5 config uses mapper seed 42; no spread in pooled summary | Run repeated map seeds and report variability. |
| Cross-validate inlier threshold over sequences | Not supplied by run5 aggregate | Hold out sequences and validate rejection threshold. |
| Hardware machine identity/details | Luca prose states RTX 3070 8 GB, 12-thread CPU; current measured machine is i7-4770 and GPU query failed | Resolve which machine generated each experiment and provide raw system inventory. |
| GT frame convention | Luca assumes cam0; run5 config says event_cam1; original EDS documentation not independently resolved | Investigate authoritative EDS/calibration provenance; preserve both hypotheses pending resolution. |
| Report values/table/figures outdated | Main shared results use 88 queries 00–03; EI-Nexus full dataset uses separate original protocol. Run5 yields 256 valid queries over 14 sequences | Recalculate only after deciding report design/protocol boundaries; do not substitute run5 values silently. |
| Figure/table regeneration | Figs 1–6, Tables 1–4 and derived plots depend on old selections/protocols; Table 4/Fig 4 EI-Nexus separate | See `PLOT_SPECIFICATIONS.md`; retain EI-Nexus distinct and identify source data for each. |

Other unresolved methodological questions in the report: whether event-camera GT frame assumption is correct; whether `R_off` is justified as in-sample correction; whether 5-frame adjacency supports the claim that results are near an upper bound; whether event representation failures arise from feature extraction, retrieval/matching, PnP or scene geometry; and the generalization of fixed window/settings beyond tested sequences. Unresolved hardware: RAM type/speed/slot population; actual GPU and driver at experiment time; exact CUDA visibility; peak host/GPU memory. Do not fill these by inference.
