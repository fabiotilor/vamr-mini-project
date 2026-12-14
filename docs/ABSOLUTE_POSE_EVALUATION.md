# Absolute pose evaluation convention

## Scientific assumption

The released EDS ground-truth trajectory is provisionally interpreted as the RGB camera (cam0) trajectory. Ground-truth poses are converted into the event-camera (cam1) frame using the official calibrated inter-camera extrinsic before comparison with event-camera localization estimates. The original EDS publication confirms that the marker-to-camera transformation has already been applied to the released ground truth, but does not explicitly identify whether the resulting camera frame is cam0 or cam1. We therefore state the cam0 interpretation as an explicit evaluation assumption rather than a verified dataset-provenance fact.

The official VRPN/site hand-eye transform is already included in the released poses and is never applied again. The only camera-frame conversion is the official RGB/event extrinsic, applied once.

## Transform chain

`T_A_B` maps coordinates from B into A. `T_W_R` is world-from-RGB, `T_W_E` is world-from-event, and `T_E_R` is event-from-RGB (`cam1.T_cn_cnm1`). The released pose is assumed to be `T_W_R`; event GT is:

```text
T_W_E = T_W_R @ inverse(T_E_R)
R_W_E = R_W_R @ R_E_R.T
c_W_E = c_W_R - R_W_R @ R_E_R.T @ t_E_R
```

All predicted poses are converted to `T_W_E` before reporting absolute errors. The RGB map is stored in arbitrary map coordinates. COLMAP `T_R_M` (camera-from-map) is inverted to obtain `T_M_R`; a Sim(3) maps map centers into world and left-multiplies camera orientations. Scale applies to centers only. Sim(3) fitting uses valid registered RGB reference cameras only; held-out query poses do not enter it. WP1 RGB estimates are transformed once into event cam1 after alignment. WP2 event estimates are already in cam1 and are compared directly.

## GT interpolation and invalid samples

`scripts/analysis/ground_truth.py` is the canonical parser/converter. Timestamps are parsed as integer microseconds using decimal arithmetic; quaternions are `xyzw`, normalized after validation, and rotations are interpolated with SciPy SLERP. Timestamp inputs must be strictly increasing and unique. Extrapolation is rejected. The maximum allowed interpolation gap is three times the sequence's median positive GT sampling interval. This robust interval-based limit rejects sequence 04's large missing-data gap while preserving normal adjacent samples.

Every selected query remains in the per-query evaluation table. Queries without GT support receive `groundtruth_valid=false` and a reason; they count as rejected and do not enter error statistics. A sequence with no valid aligned references or no valid query pose gets explicit `status=unavailable`, never zero-error metrics. Summary outputs include translation error in metres and centimetres, median/mean/P95/RMSE translation, median/mean/P95/RMSE rotation, valid/rejected query counts, valid alignment-reference count, and Sim(3) scale/rotation.

## Running evaluation

For an already completed run, evaluate saved outputs without rerunning map construction, representations, or localization:

```bash
PYTHONPATH=hloc:scripts/analysis python scripts/analysis/dataset/run_sequence_wp1_wp2.py \
  --config configs/dataset_evaluation/00_peanuts_dark_hybrid_auto_v2.json --stage evaluate
```

The post-hoc stage validates existing stage manifests and writes new files under `absolute_pose_evaluation_v1/`, preserving earlier results. The automatic hybrid suite runs `evaluate` after localization and before finalization. Full experiments are not launched by this implementation task.

Run all official sequences 00–15 in hybrid-only mode with a new suite root (this command is documented, not executed here):

```bash
python scripts/analysis/dataset/run_hybrid_dataset_suite.py \
  --dataset-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1 \
  --archive-dir /home/fabio/VAMR-mini-project/data \
  --hybrid-only \
  --suite-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/hybrid_only_all_sequences_v1
```

The suite root must not already exist. It owns fresh run outputs, configuration, status, and logs; the run writes unified per-sequence, per-representation, per-method pose accuracy to `orchestrator/hybrid_dataset_suite/pose_accuracy_all_sequences.csv` and `.json`. The hybrid-only path does not call the exhaustive baseline runner, discover or audit baselines, or compare against exhaustive outputs. Sequence extraction, E2VID assets, calibration, disk, and GPU preflight must be available before execution.

## Metric-scale distinction

Pose errors after reference-only Sim(3) alignment are absolute pose accuracy in the aligned world frame. Because the fitted Sim(3) supplies scale, those results do not demonstrate independent metric-scale recovery. Report independent scale recovery separately and only when measured without a GT-fitted scale alignment.
