#!/usr/bin/env python3
"""Diagnostic check for the ~2.2 deg reference rotation residual in run4.

Tests two hypotheses on the registered reference cameras of each sequence:
  1. GT frame assumption: released GT is rgb_cam0 (current) vs event_cam1.
  2. Constant rotation offset (R_off) between aligned map rotations and GT.

Usage:
  python scripts/analysis/check_rotation_offset.py \
    --sequences-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences \
    --run-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis" / "dataset"))

from run_sequence_wp1_wp2 import (  # noqa: E402
    GroundTruthError,
    _frame_index,
    _gt_world_rgb,
    _map_camera_pose,
    _read_gt,
    _sim3,
)


def _chordal_mean_rotation(rotations: list[np.ndarray]) -> np.ndarray:
    """Project the mean of SO(3) matrices onto SO(3) via SVD."""
    M = np.sum(rotations, axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def check_sequence(seq_dir: Path, run_dir: Path) -> dict | None:
    map_dir = run_dir / "map" / "reconstruction"
    calib_path = run_dir / "camera_calibration_resolved.json"
    if not map_dir.is_dir() or not calib_path.is_file():
        return None

    calib = json.loads(calib_path.read_text())
    T = np.asarray(calib["T_event_rgb"], dtype=float)
    rgb_ts = np.loadtxt(seq_dir / "images_timestamps.txt", dtype=np.int64)
    gt_ts, gt_pos, gt_q = _read_gt(seq_dir / "stamped_groundtruth.txt")

    rec = pycolmap.Reconstruction(str(map_dir))
    names, centers, rots = [], [], []
    for im in rec.images.values():
        c, r = _map_camera_pose(im)
        names.append(im.name)
        centers.append(c)
        rots.append(r)

    if len(names) < 3:
        return None

    source = np.asarray(centers)
    rotations = np.asarray(rots)

    out = {"n_ref": len(names)}
    for label, gt_frame in [("rgb_cam0", "rgb"), ("event_cam1", "event")]:
        valid = []
        for i, name in enumerate(names):
            try:
                c, R = _gt_world_rgb(_frame_index(name), gt_frame, rgb_ts, gt_ts, gt_pos, gt_q, T)
            except GroundTruthError:
                continue
            valid.append((i, c, R))
        if len(valid) < 3:
            out[label] = None
            continue

        idx = np.asarray([x[0] for x in valid], dtype=int)
        targets = np.asarray([x[1] for x in valid])
        target_rot = np.asarray([x[2] for x in valid])

        scale, R_align, translation = _sim3(source[idx], targets)
        aligned_R = np.einsum("ij,njk->nik", R_align, rotations[idx])

        rel_rots = [a.T @ b for a, b in zip(target_rot, aligned_R)]
        rot_err = np.degrees([Rotation.from_matrix(r).magnitude() for r in rel_rots])

        # Constant rotation offset R_off estimated from reference cameras only
        R_off = _chordal_mean_rotation(rel_rots)
        r_off_deg = float(np.degrees(Rotation.from_matrix(R_off).magnitude()))
        rot_err_corr = np.degrees([
            Rotation.from_matrix(r @ R_off.T).magnitude() for r in rel_rots
        ])

        out[label] = {
            "med_deg": float(np.median(rot_err)),
            "p95_deg": float(np.percentile(rot_err, 95)),
            "r_off_deg": r_off_deg,
            "corr_med_deg": float(np.median(rot_err_corr)),
            "corr_p95_deg": float(np.percentile(rot_err_corr, 95)),
        }
    return out


def main() -> None:
    default_ds = Path(os.environ.get(
        "VAMR_DATASET_ROOT",
        "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1",
    ))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences-root", type=Path,
                        default=Path(os.environ.get("VAMR_SEQUENCES_ROOT", default_ds / "sequences")))
    parser.add_argument("--run-root", type=Path,
                        default=Path(os.environ.get("VAMR_RUN4_ROOT", default_ds / "final_hybrid_evaluation_00_15_run4")))
    args = parser.parse_args()

    runs_dir = args.run_root / "runs"
    if not runs_dir.is_dir():
        raise SystemExit(f"Run directory not found: {runs_dir}")

    header = (f"{'Sequence':<24} {'N':>4} | "
              f"{'cam0 med':>8} {'cam0 p95':>8} | "
              f"{'cam1 med':>8} {'cam1 p95':>8} | "
              f"{'R_off(ev)':>9} {'corr med':>8} {'corr p95':>8}")
    print(header)
    print("-" * len(header))

    for seq_run in sorted(runs_dir.iterdir()):
        if not seq_run.is_dir():
            continue
        seq = seq_run.name
        res = check_sequence(args.sequences_root / seq, seq_run / "hybrid_auto_v1")
        if res is None or res.get("rgb_cam0") is None:
            continue
        c0 = res["rgb_cam0"]
        c1 = res.get("event_cam1") or {}
        print(f"{seq:<24} {res['n_ref']:>4} | "
              f"{c0['med_deg']:>7.2f}° {c0['p95_deg']:>7.2f}° | "
              f"{c1.get('med_deg', float('nan')):>7.2f}° {c1.get('p95_deg', float('nan')):>7.2f}° | "
              f"{c1.get('r_off_deg', float('nan')):>8.2f}° "
              f"{c1.get('corr_med_deg', float('nan')):>7.2f}° "
              f"{c1.get('corr_p95_deg', float('nan')):>7.2f}°")


if __name__ == "__main__":
    main()
