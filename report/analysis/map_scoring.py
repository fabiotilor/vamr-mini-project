"""Align a map to the ground truth and score localized query poses (used by the *_evaluate.py scripts).

MapEval estimates everything from the registered REFERENCE images of a map: the Sim(3) to the ground truth, the
alignment check (gate) and the constant camera-frame rotation offset R_off, which is removed from every query rotation.
Ground truth: data/gt_only/<seq>/{stamped_groundtruth,images_timestamps}.txt. GroundTruth reads the released poses as
rgb_cam0; einexus_full_evaluate.use_cam1_ground_truth() switches this to event_cam1, the convention of the report.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from ground_truth import GroundTruth, GroundTruthError, rgb_pose_to_event  # noqa: E402

RUNS = ROOT / "data/own_run4/runs"
GT = ROOT / "data/gt_only"


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def sim3(source, target):  # = run_sequence_wp1_wp2._sim3
    ms, mt = source.mean(0), target.mean(0)
    x, y = source - ms, target - mt
    u, s, vt = np.linalg.svd(x.T @ y / len(source))
    corr = np.eye(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        corr[-1, -1] = -1
    rot = vt.T @ corr @ u.T
    scale = float(np.sum(s * np.diag(corr)) / np.mean(np.sum(x * x, 1)))
    return scale, rot, mt - scale * rot @ ms


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1; M = U @ Vt
    return M


class MapEval:
    """Sim(3), gate and rotation offset of one map, from its registered reference images only."""

    def __init__(self, seq, rec_dir, query_seq=None):
        """Sim(3), gate and offset from the map of `seq`; GT for scoring from `query_seq` (default: same)."""
        run = RUNS / seq / "hybrid_auto_v1"
        self.T_E_R = np.asarray(json.loads((run / "prepared_sequence.json").read_text())
                                ["camera_calibration"]["T_event_rgb"], float)
        self.R_ER = self.T_E_R[:3, :3]
        self.gt = GroundTruth.from_file(GT / seq / "stamped_groundtruth.txt")
        stamps = np.loadtxt(GT / seq / "images_timestamps.txt", dtype=np.int64)
        rec = pycolmap.Reconstruction(str(rec_dir))
        src, tgt, Rm, Rg = [], [], [], []
        for im in rec.images.values():
            if not im.has_pose:
                continue
            p = im.cam_from_world()
            try:
                c, R = self.gt.interpolate_rgb(int(stamps[int(Path(im.name).stem.split("_")[-1])]))
            except GroundTruthError:
                continue
            Rwc = p.rotation.matrix().T
            src.append(-Rwc @ np.asarray(p.translation)); tgt.append(c); Rm.append(Rwc); Rg.append(R.as_matrix())
        src, tgt, Rm, Rg = map(np.asarray, (src, tgt, Rm, Rg))
        self.s, self.R, self.t = sim3(src, tgt)
        pos = np.linalg.norm((self.s * (self.R @ src.T)).T + self.t - tgt, axis=1)
        Ra = np.einsum("ij,njk->nik", self.R, Rm)
        rot = np.array([angle(a.T @ b) for a, b in zip(Ra, Rg)])
        self.p95 = (float(np.percentile(pos, 95)), float(np.percentile(rot, 95)))
        self.ref_rot_median = float(np.median(rot))
        self.gate = self.p95[0] <= 0.20 and self.p95[1] <= 10.0
        self.R_off = chordal_mean(np.einsum("nji,njk->nik", Ra, Rg))
        if query_seq and query_seq != seq:  # cross-sequence queries: same mocap world, GT of the query sequence
            self.gt = GroundTruth.from_file(GT / query_seq / "stamped_groundtruth.txt")
        self.ref_rot_median_corr = float(np.median([angle((a @ self.R_off).T @ b) for a, b in zip(Ra, Rg)]))

    def score(self, r):
        try:
            gc, gR = self.gt.interpolate_event(int(r.timestamp_us), self.T_E_R)
        except GroundTruthError:
            return None
        if not self.gate:
            return None
        if not r.returned:
            return np.nan, np.nan, np.nan
        Rcw = Rotation.from_quat([r.qx, r.qy, r.qz, r.qw]).as_matrix()
        c = self.s * (self.R @ (-Rcw.T @ np.array([r.tx, r.ty, r.tz]))) + self.t
        Rw = self.R @ Rcw.T
        if r.method == "RGB":
            c, Rw = rgb_pose_to_event(c, Rotation.from_matrix(Rw), self.T_E_R)
            Rw = Rw.as_matrix()
        Rcorr = Rw @ self.R_ER @ self.R_off @ self.R_ER.T
        G = gR.as_matrix()
        return float(np.linalg.norm(c - gc)), angle(Rw.T @ G), angle(Rcorr.T @ G)


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h
