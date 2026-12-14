#!/usr/bin/env python3
"""Deterministic, sequence-independent hybrid COLMAP initialization ranking."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import h5py
import numpy as np
import pycolmap

from hloc.utils.io import find_pair


@dataclass(frozen=True)
class InitializationThresholds:
    minimum_verified_inliers: int = 100
    minimum_cheirality_fraction: float = 0.60
    minimum_median_parallax_deg: float = 1.0
    maximum_median_parallax_deg: float = 60.0
    minimum_grid_cells_per_image: int = 4
    grid_rows: int = 4
    grid_columns: int = 4


def assess_verified_pair(pair: tuple[str, str], essential: np.ndarray,
                         keypoints1: np.ndarray, keypoints2: np.ndarray,
                         inlier_matches: np.ndarray, raw_match_count: int,
                         camera_params: list[float], image_size: tuple[int, int] = (640, 480),
                         thresholds: InitializationThresholds = InitializationThresholds()) -> dict:
    """Measure support, spatial spread, cheirality, and triangulation parallax.

    `inlier_matches` are the fresh COLMAP geometrically verified feature-index
    pairs. No external map, baseline match, or baseline geometry is consumed.
    """
    name1, name2 = pair
    matches = np.asarray(inlier_matches, dtype=np.int64)
    k1, k2 = np.asarray(keypoints1, dtype=np.float64), np.asarray(keypoints2, dtype=np.float64)
    result = {"image_names": [name1, name2], "raw_lightglue_matches": int(raw_match_count),
              "verified_inliers": int(len(matches)), "eligible": False, "rejection_reasons": []}
    reasons = result["rejection_reasons"]
    if len(pair) != 2 or name1 == name2:
        reasons.append("invalid_pair_names")
        return result
    if matches.ndim != 2 or matches.shape[1] != 2 or len(matches) < thresholds.minimum_verified_inliers:
        reasons.append("insufficient_verified_inliers")
        return result
    if (k1.ndim != 2 or k2.ndim != 2 or k1.shape[1:] != (2,) or k2.shape[1:] != (2,)
            or matches.min() < 0 or matches[:, 0].max() >= len(k1) or matches[:, 1].max() >= len(k2)):
        reasons.append("invalid_inlier_feature_indices")
        return result
    params = np.asarray(camera_params, dtype=np.float64)
    if params.shape != (8,) or not np.isfinite(params).all():
        reasons.append("invalid_opencv_camera_parameters")
        return result
    fx, fy, cx, cy, k1d, k2d, p1d, p2d = params
    K = np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    distortion = np.asarray([k1d, k2d, p1d, p2d], dtype=np.float64)
    E = np.asarray(essential, dtype=np.float64)
    if E.shape != (3, 3) or not np.isfinite(E).all():
        reasons.append("invalid_essential_matrix")
        return result

    p1 = k1[matches[:, 0]].astype(np.float64)
    p2 = k2[matches[:, 1]].astype(np.float64)
    try:
        # Recover relative pose from the freshly verified E and only its inliers.
        u1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), K, distortion, P=K).reshape(-1, 2)
        u2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), K, distortion, P=K).reshape(-1, 2)
        cheirality_count, R, t, mask = cv2.recoverPose(E, u1, u2, K)
        selected = mask.reshape(-1) != 0
        cheirality_fraction = float(cheirality_count / len(matches))
        n1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), K, distortion).reshape(-1, 2)
        n2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), K, distortion).reshape(-1, 2)
        P1 = np.column_stack((np.eye(3), np.zeros(3)))
        P2 = np.column_stack((R, t.reshape(3)))
        homogeneous = cv2.triangulatePoints(P1, P2, n1.T, n2.T)
        xyz = homogeneous[:3] / homogeneous[3:4]
        xyz2 = R @ xyz + t.reshape(3, 1)
        selected &= (xyz[2] > 0) & (xyz2[2] > 0)
        ray1 = np.vstack((n1.T, np.ones((1, len(n1)))))
        ray2_cam2 = np.vstack((n2.T, np.ones((1, len(n2)))))
        ray2_cam1 = R.T @ ray2_cam2
        cosines = np.sum(ray1 * ray2_cam1, axis=0) / (
            np.linalg.norm(ray1, axis=0) * np.linalg.norm(ray2_cam1, axis=0))
        angles = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
        valid_angles = angles[selected]
        if not len(valid_angles):
            raise ValueError("No positive-depth triangulated inliers")
        median_parallax = float(np.median(valid_angles))
        p50_parallax = float(np.percentile(valid_angles, 50))
    except (cv2.error, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        reasons.append(f"pose_or_triangulation_failed:{type(exc).__name__}")
        return result

    width, height = image_size
    def grid_coverage(points: np.ndarray) -> int:
        cols = np.clip((points[:, 0] / width * thresholds.grid_columns).astype(int),
                       0, thresholds.grid_columns - 1)
        rows = np.clip((points[:, 1] / height * thresholds.grid_rows).astype(int),
                       0, thresholds.grid_rows - 1)
        return int(len(set(zip(rows.tolist(), cols.tolist()))))

    coverage1, coverage2 = grid_coverage(p1), grid_coverage(p2)
    match_ratio = float(len(matches) / max(1, raw_match_count))
    coverage = math.sqrt((coverage1 / (thresholds.grid_rows * thresholds.grid_columns)) *
                         (coverage2 / (thresholds.grid_rows * thresholds.grid_columns)))
    support = min(1.0, len(matches) / 200.0)
    parallax_score = min(1.0, median_parallax / 8.0)
    score = (0.30 * support + 0.20 * match_ratio + 0.20 * coverage
             + 0.20 * parallax_score + 0.10 * cheirality_fraction)
    if cheirality_fraction < thresholds.minimum_cheirality_fraction:
        reasons.append("low_cheirality_fraction")
    if not thresholds.minimum_median_parallax_deg <= median_parallax <= thresholds.maximum_median_parallax_deg:
        reasons.append("unsuitable_median_parallax")
    if min(coverage1, coverage2) < thresholds.minimum_grid_cells_per_image:
        reasons.append("insufficient_spatial_coverage")
    result.update({"cheirality_inliers": int(cheirality_count),
                   "cheirality_fraction": cheirality_fraction,
                   "median_triangulation_parallax_deg": median_parallax,
                   "positive_depth_triangulated_inliers": int(selected.sum()),
                   "spatial_grid_cells": [coverage1, coverage2],
                   "verified_to_lightglue_ratio": match_ratio,
                   "quality_score": float(score),
                   "eligible": not reasons})
    return result


def rank_initialization_candidates(candidates: list[dict]) -> list[dict]:
    """Rank eligible candidates deterministically by combined geometry quality."""
    return sorted((candidate for candidate in candidates if candidate.get("eligible")),
                  key=lambda item: (-float(item["quality_score"]),
                                    -float(item["verified_to_lightglue_ratio"]),
                                    -int(item["verified_inliers"]),
                                    -float(item["median_triangulation_parallax_deg"]),
                                    tuple(item["image_names"])))


def rank_fresh_database_candidates(pair_rows: list[tuple[str, str]], database,
                                   image_ids: dict[str, int], feature_path,
                                   match_path, camera_params: list[float],
                                   thresholds: InitializationThresholds = InitializationThresholds()
                                   ) -> tuple[list[dict], list[dict]]:
    """Score only pairs in this hybrid graph using this run's HDF5 and COLMAP DB."""
    keypoints: dict[str, np.ndarray] = {}
    evaluated = []
    with h5py.File(feature_path, "r") as features, h5py.File(match_path, "r") as match_file:
        for name1, name2 in pair_rows:
            geometry = database.read_two_view_geometry(image_ids[name1], image_ids[name2])
            if int(geometry.config) != int(pycolmap.TwoViewGeometryConfiguration.CALIBRATED):
                continue
            key, reverse = find_pair(match_file, name1, name2)
            if "matches0" not in match_file[key]:
                continue
            match0 = match_file[key]["matches0"][:]
            index0 = np.flatnonzero(match0 >= 0)
            lightglue_pairs = np.column_stack((index0, match0[index0])).astype(np.int64)
            if reverse:
                lightglue_pairs = lightglue_pairs[:, ::-1]
            raw_count = len(lightglue_pairs)
            lightglue_set = {tuple(map(int, row)) for row in lightglue_pairs}
            verified = np.asarray(geometry.inlier_matches, dtype=np.int64)
            if verified.ndim != 2 or verified.shape[1:] != (2,) or any(
                    tuple(map(int, row)) not in lightglue_set for row in verified):
                evaluated.append({"image_names": [name1, name2], "raw_lightglue_matches": raw_count,
                    "verified_inliers": int(len(verified)), "eligible": False,
                    "rejection_reasons": ["verified_geometry_not_subset_of_lightglue_matches"]})
                continue
            for name in (name1, name2):
                if name not in keypoints:
                    keypoints[name] = features[name]["keypoints"][:]
            result = assess_verified_pair((name1, name2), geometry.E,
                keypoints[name1], keypoints[name2], verified,
                raw_count, camera_params, thresholds=thresholds)
            evaluated.append(result)
    ranked = rank_initialization_candidates(evaluated)
    return ranked, evaluated
