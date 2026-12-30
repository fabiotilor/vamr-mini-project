# EI-Nexus experiment inventory (separate protocol)

EI-Nexus is a separate experiment from run5. Its source is Luca commit `5769ff7`, under `report/analysis/out/einexus_full_*.csv`; selected exports are in `ei_nexus/`. Do not append these rows to the run5 WP1/WP2 dataset.

The report says EI-Nexus uses the original WP3 protocol: pretrained MVSEC model, 16-bin voxel grid plus event mask, its own retrieval of 10 map candidates from a count image of its own window, EI-Nexus keypoints/descriptors and LightGlue, nearest SfM keypoint lift within 3 px, then evaluation with reference-only Sim(3), quality gate and rotation offset. Window sweep: trailing t5/t10/t20/t50/t100 and centered c10. Reported 242-query full-GT population across 11 sequences (00–03, 06–09, 11, 13, 14); partial 04/05/12 have 4/5/5 queries, and 10/15 alignment fails.

Luca summary CSV results: EI-Nexus t5 128/242 (52.89%), t10 175/242 (72.31%), t20 190/242 (78.51%), t50 170/242 (70.25%), t100 137/242 (56.61%), c10 163/242 (67.36%). The separate table also contains run4-derived/original-protocol RGB/E2VID/count/time-surface numbers (239, 229, 216, 217), which are not run5 values.

Run5 and EI-Nexus can be compared only with prominent qualification: both refer to EDS-like sequences and use a related reference-only alignment/threshold framework, but differ in retrieval, map provenance/protocol, window policy, representation/matcher, and possibly frame assumption/version. The Luca report itself says the full dataset comparison mixes protocol and method. EI-Nexus window-length sweep is internally comparable within its own protocol; it is not a controlled comparison to run5 WP2 modalities.

The source run scripts and evaluator are listed in `MANIFEST.csv`. Full per-query EI-Nexus exports were not copied because branch path is a read-only checkout and package is space-conscious; summary/conditions/events/per-sequence/query/McNemar/LOSO tables are included. The report's Table 4 and Figure 4 depend on this experiment; Figure 5 and discussion also reuse its original-protocol subsets.
