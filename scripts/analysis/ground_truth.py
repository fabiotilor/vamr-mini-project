"""Canonical EDS ground-truth parsing, interpolation, and camera conversion.

Conventions: ``T_A_B`` maps coordinates from B to A. Released EDS poses are
provisionally interpreted as ``T_W_R`` (RGB cam0 to world). Localization
targets are event cam1 poses ``T_W_E``. The cam0 assumption is methodological,
not verified dataset provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import re
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

RELEASED_FRAME = "rgb_cam0"
TARGET_FRAME = "event_cam1"
MAX_GAP_FACTOR = 3.0


class GroundTruthError(ValueError):
    """Invalid ground-truth data or unsupported interpolation request."""


@dataclass(frozen=True)
class GroundTruth:
    timestamps_us: np.ndarray
    centers_W_R: np.ndarray
    rotations_W_R: Rotation
    median_interval_us: int
    max_interpolation_gap_us: int

    @classmethod
    def from_file(cls, path: Path, max_gap_factor: float = MAX_GAP_FACTOR):
        ts, centers, quats = [], [], []
        for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 8:
                raise GroundTruthError(f"line {line_no}: expected timestamp, xyz, qx qy qz qw")
            try:
                ts.append(int((Decimal(fields[0]) * Decimal(1_000_000)).to_integral_value()))
                centers.append([float(x) for x in fields[1:4]])
                quats.append([float(x) for x in fields[4:8]])
            except Exception as exc:
                raise GroundTruthError(f"line {line_no}: malformed pose: {exc}") from exc
        return cls.from_arrays(ts, centers, quats, max_gap_factor)

    @classmethod
    def from_arrays(cls, timestamps_us, centers_W_R, quaternions_xyzw,
                    max_gap_factor: float = MAX_GAP_FACTOR):
        ts = np.asarray(timestamps_us, dtype=np.int64)
        p = np.asarray(centers_W_R, dtype=float)
        q = np.asarray(quaternions_xyzw, dtype=float)
        if ts.ndim != 1 or len(ts) < 2 or p.shape != (len(ts), 3) or q.shape != (len(ts), 4):
            raise GroundTruthError("expected >=2 timestamps and matching Nx3 centers/Nx4 xyzw quaternions")
        delta = np.diff(ts)
        if np.any(delta == 0):
            raise GroundTruthError("duplicate ground-truth timestamps")
        if np.any(delta < 0):
            raise GroundTruthError("ground-truth timestamps are not strictly increasing")
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
            raise GroundTruthError("ground-truth pose contains non-finite values")
        norms = np.linalg.norm(q, axis=1)
        if np.any(norms < 1e-10) or np.any(np.abs(norms - 1) > 1e-2):
            raise GroundTruthError("invalid quaternion norms")
        if max_gap_factor <= 1:
            raise GroundTruthError("max_gap_factor must be > 1")
        median = int(np.median(delta))
        return cls(ts, p, Rotation.from_quat(q / norms[:, None]), median,
                   int(np.ceil(median * max_gap_factor)))

    def interpolate_rgb(self, timestamp_us: int):
        t = int(timestamp_us)
        if t < int(self.timestamps_us[0]) or t > int(self.timestamps_us[-1]):
            raise GroundTruthError("timestamp outside ground-truth range")
        right = int(np.searchsorted(self.timestamps_us, t, side="left"))
        if right < len(self.timestamps_us) and int(self.timestamps_us[right]) == t:
            return self.centers_W_R[right].copy(), self.rotations_W_R[right]
        left = right - 1
        gap = int(self.timestamps_us[right] - self.timestamps_us[left])
        if gap > self.max_interpolation_gap_us:
            raise GroundTruthError(f"timestamp inside ground-truth gap ({gap} us > {self.max_interpolation_gap_us} us)")
        alpha = (t - int(self.timestamps_us[left])) / gap
        center = (1 - alpha) * self.centers_W_R[left] + alpha * self.centers_W_R[right]
        interp_times = np.array([0., 1.])
        rotation = Slerp(interp_times, self.rotations_W_R[[left, right]])([alpha])[0]
        return center, rotation

    def interpolate_event(self, timestamp_us: int, T_E_R: np.ndarray):
        center_W_R, rotation_W_R = self.interpolate_rgb(timestamp_us)
        return rgb_pose_to_event(center_W_R, rotation_W_R, T_E_R)


def validate_extrinsic(T_E_R):
    T = np.asarray(T_E_R, dtype=float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise GroundTruthError("T_E_R must be a finite 4x4 matrix")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9):
        raise GroundTruthError("T_E_R has invalid homogeneous bottom row")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1, atol=1e-5):
        raise GroundTruthError("T_E_R rotation is not in SO(3)")
    return T


def load_official_T_E_R(calibration_zip: Path) -> tuple[np.ndarray, str]:
    with zipfile.ZipFile(calibration_zip) as archive:
        candidates = [name for name in archive.namelist() if "camchain" in name and name.endswith(".yaml")]
        if not candidates:
            raise GroundTruthError("official calibration archive has no camchain YAML")
        text = archive.read(candidates[0]).decode("utf-8")
    match = re.search(r"(?ms)^cam1:.*?^  T_cn_cnm1:\s*\n((?:^  - \[[^]]+\]\s*\n){4})", text)
    if not match:
        raise GroundTruthError("cam1.T_cn_cnm1 missing from official calibration")
    rows = re.findall(r"\[([^]]+)\]", match.group(1))
    T = np.array([[float(value.strip()) for value in row.split(",")] for row in rows])
    return validate_extrinsic(T), candidates[0]


def event_pose_to_rgb(center_W_E, rotation_W_E: Rotation, T_E_R):
    """Compose ``T_W_R = T_W_E T_E_R`` (inverse of canonical GT conversion)."""
    T = validate_extrinsic(T_E_R)
    R_W_E = rotation_W_E.as_matrix()
    return np.asarray(center_W_E) + R_W_E @ T[:3, 3], Rotation.from_matrix(R_W_E @ T[:3, :3])


def rgb_pose_to_event(center_W_R, rotation_W_R: Rotation, T_E_R):
    """Compose ``T_W_E = T_W_R inverse(T_E_R)`` exactly once."""
    T = validate_extrinsic(T_E_R)
    R_W_R = rotation_W_R.as_matrix()
    T_R_E = np.linalg.inv(T)
    return (np.asarray(center_W_R) + R_W_R @ T_R_E[:3, 3],
            Rotation.from_matrix(R_W_R @ T_R_E[:3, :3]))


def pose_errors(center_est, rotation_est, center_gt, rotation_gt):
    delta = rotation_gt.inv() * rotation_est
    return float(np.linalg.norm(np.asarray(center_est) - center_gt)), float(np.degrees(delta.magnitude()))


def summarize_pose_errors(rows):
    """Aggregate valid returned poses while counting invalid GT rows explicitly."""
    valid = [r for r in rows if r.get("groundtruth_valid") and
             r.get("position_error_m") not in (None, "") and
             r.get("rotation_error_deg") not in (None, "")]
    p = np.asarray([float(r["position_error_m"]) for r in valid], dtype=float)
    a = np.asarray([float(r["rotation_error_deg"]) for r in valid], dtype=float)
    def stats(values):
        if not len(values):
            return {"median": None, "mean": None, "p95": None, "rmse": None}
        return {"median": float(np.median(values)), "mean": float(np.mean(values)),
                "p95": float(np.percentile(values, 95)),
                "rmse": float(np.sqrt(np.mean(values * values)))}
    pos, rot = stats(p), stats(a)
    return {"valid_evaluated_queries": len(valid),
            "rejected_queries": sum(not bool(r.get("groundtruth_valid")) for r in rows),
            "position_error_m": pos,
            "position_error_cm": {k: (None if v is None else v * 100) for k, v in pos.items()},
            "rotation_error_deg": rot}
