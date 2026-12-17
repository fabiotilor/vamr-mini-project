"""Constant rotation offset between the RGB map and the released ground truth.

Uses REFERENCE images only (never queries) to
  1. reproduce the reference rotation residual of the run4 Sim(3) alignment,
  2. compare the two ground-truth frame hypotheses (released poses = cam0 vs cam1),
  3. estimate a constant camera-frame offset R_off per sequence, and
  4. re-score every saved query pose with R_off removed (positions unchanged).

Inputs (all local, read-only):
  data/own_run4/runs/<seq>/hybrid_auto_v1/        map + Sim(3) + reference list
  data/gt_only/<seq>/                             official stamped_groundtruth.txt + images_timestamps.txt
  data/wp4_own_half/all_queries_all_methods.csv   saved per-query poses (WP1-WP3)
Outputs: report/analysis/out/*.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from scipy.spatial.transform import Rotation as Rot, Slerp

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/own_run4/runs"
GT = ROOT / "data/gt_only"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
SEQS = sorted(p.name for p in RUNS.iterdir())


def angle_deg(R):
    """Rotation angle of one or many 3x3 matrices."""
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(tr))


def gt_rotations(seq, stamps_us):
    """Interpolated released GT rotations (world_from_body) at the given times.
    Returns (R, valid) with the run4 gap rule: no extrapolation, gap <= 3x median."""
    g = np.loadtxt(GT / seq / "stamped_groundtruth.txt", comments="#")
    t = g[:, 0] * 1e6
    R = Rot.from_quat(g[:, 4:8])  # qx qy qz qw
    slerp = Slerp(t, R)
    stamps_us = np.asarray(stamps_us, dtype=float)
    valid = (stamps_us >= t[0]) & (stamps_us <= t[-1])
    idx = np.clip(np.searchsorted(t, stamps_us), 1, len(t) - 1)
    gap = t[idx] - t[idx - 1]
    valid &= gap <= 3 * np.median(np.diff(t))
    out = np.full((len(stamps_us), 3, 3), np.nan)
    if valid.any():
        out[valid] = slerp(stamps_us[valid]).as_matrix()
    return out, valid


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(Rs.sum(axis=0))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1
        M = U @ Vt
    return M


rows, offsets = [], {}
for seq in SEQS:
    run = RUNS / seq / "hybrid_auto_v1"
    hyp = json.loads((run / "frame_alignment_hypotheses.json").read_text())["rgb_gt_hypothesis"]
    S = np.array(hyp["sim3_rotation"])  # world_from_map rotation
    calib = json.loads((run / "prepared_sequence.json").read_text())["camera_calibration"]
    R_ER = np.array(calib["T_event_rgb"])[:3, :3]
    stamps = np.loadtxt(GT / seq / "images_timestamps.txt", dtype=np.int64)

    rec = pycolmap.Reconstruction(str(run / "map/reconstruction"))
    names, R_est = [], []
    for img in rec.images.values():
        if not img.has_pose:
            continue
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        R_cw = cfw.rotation.matrix()
        names.append(img.name)
        R_est.append(S @ R_cw.T)  # world_from_cam0 (estimated, aligned)
    frames = np.array([int(Path(n).stem.split("_")[-1]) for n in names])
    R_est = np.array(R_est)
    R_gt, valid = gt_rotations(seq, stamps[frames])
    R_est, R_gt = R_est[valid], R_gt[valid]

    # Hypothesis A (run4): released poses are cam0  -> R_W_R = R_gt
    resA = np.einsum("nji,njk->nik", R_est, R_gt)              # R_est^T R_gt (cam frame)
    # Hypothesis B: released poses are cam1        -> R_W_R = R_gt @ R_ER
    resB = np.einsum("nji,njk->nik", R_est, R_gt @ R_ER)
    R_off = chordal_mean(resA)                                  # camera-frame offset, hyp. A
    after = angle_deg(np.einsum("nji,njk->nik", R_est @ R_off, R_gt))
    # world-frame alternative, for comparison: R_gt = L R_est
    L = chordal_mean(np.einsum("nij,nkj->nik", R_gt, R_est))
    afterL = angle_deg(np.einsum("nji,njk->nik", L @ R_est, R_gt))
    offsets[seq] = (R_off, R_ER)
    rows.append(dict(sequence=seq, references=len(R_est),
                     run4_reported_median=hyp["rotation_residual_deg_median_p95"][0],
                     hypA_cam0_median=np.median(angle_deg(resA)),
                     hypB_cam1_median=np.median(angle_deg(resB)),
                     offset_deg=angle_deg(R_off),
                     offset_axis=np.round(Rot.from_matrix(R_off).as_rotvec() / max(np.radians(angle_deg(R_off)), 1e-9), 3).tolist(),
                     after_camframe_median=np.median(after), after_camframe_p95=np.percentile(after, 95),
                     after_worldframe_median=np.median(afterL)))

ref = pd.DataFrame(rows)
ref["extrinsic_rotation_deg"] = angle_deg(R_ER)
ref.to_csv(OUT / "reference_rotation_residuals.csv", index=False)
pd.set_option("display.width", 220)
print(ref.round(3).to_string(index=False))

# ---- re-score the saved query poses with R_off removed ----------------------
q = pd.read_csv(ROOT / "data/wp4_own_half/all_queries_all_methods.csv")
q = q[q.groundtruth_valid == True].copy()
# WP3 saves hloc-format poses (name qw qx qy qz tx ty tz = event_cam_from_map) but no matrices.
_wp3_cache = {}


def wp3_rotations(r):
    variant = r.method.split("_")[-1]
    key = (r.sequence, variant)
    if key not in _wp3_cache:
        poses = {}
        f = ROOT / "data/wp3_einexus_v1/primary" / r.sequence / variant / "localization_results.txt"
        if f.exists():
            for line in f.read_text().split("\n"):
                if line.strip():
                    n, *v = line.split()
                    poses[n] = np.array(v, dtype=float)
        _wp3_cache[key] = poses
    v = _wp3_cache[key].get(f"frame_{int(r.frame):010d}.png")
    if v is None:
        return None, None
    run = RUNS / r.sequence / "hybrid_auto_v1"
    S = np.array(json.loads((run / "frame_alignment_hypotheses.json").read_text())["rgb_gt_hypothesis"]["sim3_rotation"])
    R_cw = Rot.from_quat([v[1], v[2], v[3], v[0]]).as_matrix()
    R_est = S @ R_cw.T
    stamps = np.loadtxt(GT / r.sequence / "images_timestamps.txt", dtype=np.int64)
    R_gt_R, ok = gt_rotations(r.sequence, [stamps[int(r.frame)]])
    if not ok[0]:
        return None, None
    R_ER = offsets[r.sequence][1]
    return R_est, R_gt_R[0] @ R_ER.T  # T_W_E = T_W_R inv(T_E_R)


new_rot, wp3_check = [], []
for _, r in q.iterrows():
    R_off, R_ER = offsets[r.sequence]
    if isinstance(r.estimated_event_rotation_W_E, str):
        R_est = np.array(json.loads(r.estimated_event_rotation_W_E))
        R_gt = np.array(json.loads(r.groundtruth_event_rotation_W_E))
    else:  # WP3 rows: the CSV stores no matrices, rebuild them from the saved poses
        R_est, R_gt = wp3_rotations(r)
        if R_est is None:
            new_rot.append(r.rotation_error_deg)
            continue
        wp3_check.append(abs(angle_deg(R_est.T @ R_gt) - r.rotation_error_deg))
    # event pose = cam0 pose composed with the extrinsic: correct in cam0 frame
    R_corr = R_est @ R_ER @ R_off @ R_ER.T
    new_rot.append(angle_deg(R_corr.T @ R_gt))
q["rotation_error_deg_raw"] = q.rotation_error_deg
q["rotation_error_deg_corr"] = new_rot
# sanity: the raw recomputation must match the saved errors
raw_check = [angle_deg(np.array(json.loads(a)).T @ np.array(json.loads(b))) if isinstance(a, str) else np.nan
             for a, b in zip(q.estimated_event_rotation_W_E, q.groundtruth_event_rotation_W_E)]
print("queries without a saved rotation:", q.estimated_event_rotation_W_E.map(lambda a: not isinstance(a, str)).groupby(q.method).sum().to_dict())
print("WP3 max |recomputed - saved| rotation error:", max(wp3_check) if wp3_check else None)
print("max |recomputed - saved| rotation error:", np.nanmax(np.abs(np.array(raw_check) - q.rotation_error_deg)))
q["success_raw"] = (q.position_error_m <= 0.10) & (q.rotation_error_deg_raw <= 5)
q["success_corr"] = (q.position_error_m <= 0.10) & (q.rotation_error_deg_corr <= 5)
q[["method", "sequence", "frame", "cohort", "position_error_cm", "rotation_error_deg_raw",
   "rotation_error_deg_corr", "success_raw", "success_corr"]].to_csv(OUT / "queries_offset_corrected.csv", index=False)

full = q[q.cohort == "full_gt"]
summ = full.groupby("method").agg(success_raw=("success_raw", "sum"), success_corr=("success_corr", "sum"),
                                  n=("success_raw", "size"),
                                  rot_med_raw=("rotation_error_deg_raw", "median"),
                                  rot_med_corr=("rotation_error_deg_corr", "median"),
                                  rot_p90_corr=("rotation_error_deg_corr", lambda x: np.percentile(x, 90)))
summ.to_csv(OUT / "summary_offset_corrected.csv")
print(summ.round(2).to_string())
per = q.pivot_table(index="sequence", columns="method", values="success_corr", aggfunc="sum")
per.to_csv(OUT / "per_sequence_offset_corrected.csv")
print(per.to_string())
