#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
OUTPUT = DATA / "hloc/full_coverage_no_query"

LOG_PATH = OUTPUT / "localization_results.txt_logs.pkl"
ERROR_PATH = OUTPUT / "common_map_comparison.csv"
MAP_PATH = DATA / "reconstruction_superpoint_common"

OUT_PATH = OUTPUT / "3d_geometry_diagnostics.csv"

EPS_TRANSLATION = 1e-5


def frame_index(name):
    try:
        return int(Path(name).stem.split("_")[-1])
    except (ValueError, IndexError):
        return None


def find_best_cluster(query_log):
    candidates = []

    for cluster in query_log.get("log_clusters", []):
        pnp = cluster.get("PnP_ret")

        if not isinstance(pnp, dict):
            continue

        if "inlier_mask" not in pnp:
            continue

        candidates.append(cluster)

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda c: int(c["PnP_ret"].get("num_inliers", 0)),
    )


def camera_parameters(camera):
    p = np.asarray(camera.params, dtype=np.float64)

    if len(p) < 8:
        raise ValueError(
            f"Expected OPENCV camera with 8 parameters, got {len(p)}"
        )

    K = np.array([
        [p[0], 0.0, p[2]],
        [0.0, p[1], p[3]],
        [0.0, 0.0, 1.0],
    ])

    distortion = p[4:8].reshape(1, 4)

    return K, distortion


def project_points(points, R, t, K, distortion):
    rvec, _ = cv2.Rodrigues(R)

    projected, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64),
        rvec,
        np.asarray(t, dtype=np.float64).reshape(3, 1),
        K,
        distortion,
    )

    return projected.reshape(-1, 2)


def get_track_length(point):
    try:
        return len(point.track.elements)
    except Exception:
        try:
            return len(point.track)
        except Exception:
            return np.nan


def calculate_translation_sensitivity(
    points_world, R, t, camera
):
    """
    Numerical image-space Jacobian for camera-frame translation.

    Parameters are translations in metres along camera X, Y and Z.
    The result describes local sensitivity around the PnP solution.
    """

    K, distortion = camera_parameters(camera)

    base = project_points(
        points_world, R, t, K, distortion
    )

    J = np.zeros((2 * len(points_world), 3), dtype=np.float64)

    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = EPS_TRANSLATION

        plus = project_points(
            points_world,
            R,
            t + delta,
            K,
            distortion,
        )

        minus = project_points(
            points_world,
            R,
            t - delta,
            K,
            distortion,
        )

        J[:, axis] = (
            (plus - minus) / (2.0 * EPS_TRANSLATION)
        ).reshape(-1)

    singular_values = np.linalg.svd(
        J, compute_uv=False
    )

    norms = np.linalg.norm(J, axis=0)

    condition = (
        singular_values[0] / singular_values[-1]
        if singular_values[-1] > 1e-12
        else np.inf
    )

    return {
        "translation_jacobian_condition": float(condition),
        "translation_sigma_min": float(singular_values[-1]),
        "translation_sigma_max": float(singular_values[0]),
        "translation_sensitivity_x": float(norms[0]),
        "translation_sensitivity_y": float(norms[1]),
        "translation_sensitivity_z": float(norms[2]),
    }


def analyze_geometry(points_world, reconstruction, pose, camera):
    """
    Analyse unique map points in the estimated query camera frame.
    """

    R = np.asarray(
        pose.rotation.matrix(), dtype=np.float64
    )
    t = np.asarray(
        pose.translation, dtype=np.float64
    ).reshape(3)

    camera_points = (R @ points_world.T).T + t

    positive = camera_points[:, 2] > 1e-6

    points_world = points_world[positive]
    camera_points = camera_points[positive]

    if len(camera_points) < 6:
        raise ValueError(
            "Fewer than six points have positive camera depth."
        )

    x = camera_points[:, 0]
    y = camera_points[:, 1]
    z = camera_points[:, 2]

    centered = camera_points - camera_points.mean(axis=0)

    covariance = np.cov(centered.T)

    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.sort(
        np.maximum(eigenvalues, 0)
    )[::-1]

    eig_sum = max(float(eigenvalues.sum()), 1e-12)

    # A small ratio means the point cloud is concentrated
    # in a lower-dimensional structure.
    eigen_ratio_2_1 = (
        eigenvalues[1] / eigenvalues[0]
        if eigenvalues[0] > 1e-12 else np.nan
    )

    eigen_ratio_3_1 = (
        eigenvalues[2] / eigenvalues[0]
        if eigenvalues[0] > 1e-12 else np.nan
    )

    eigen_fraction_1 = eigenvalues[0] / eig_sum
    eigen_fraction_2 = eigenvalues[1] / eig_sum
    eigen_fraction_3 = eigenvalues[2] / eig_sum

    # Recover map-point quality statistics.
    point_errors = []
    track_lengths = []

    # The caller passes unique points, but we need their IDs
    # separately for point quality. These are added below.

    return {
        "num_positive_depth_points": len(camera_points),

        "depth_min": float(np.min(z)),
        "depth_p10": float(np.percentile(z, 10)),
        "depth_median": float(np.median(z)),
        "depth_p90": float(np.percentile(z, 90)),
        "depth_p95": float(np.percentile(z, 95)),
        "depth_max": float(np.max(z)),
        "depth_std": float(np.std(z)),
        "depth_iqr": float(
            np.percentile(z, 75) - np.percentile(z, 25)
        ),
        "depth_relative_spread": float(
            np.std(z) / max(np.median(z), 1e-9)
        ),

        "camera_x_std": float(np.std(x)),
        "camera_y_std": float(np.std(y)),
        "camera_z_std": float(np.std(z)),

        "camera_x_extent": float(np.ptp(x)),
        "camera_y_extent": float(np.ptp(y)),
        "camera_z_extent": float(np.ptp(z)),

        "lateral_spread": float(
            np.sqrt(np.std(x) ** 2 + np.std(y) ** 2)
        ),

        "cov_eigenvalue_1": float(eigenvalues[0]),
        "cov_eigenvalue_2": float(eigenvalues[1]),
        "cov_eigenvalue_3": float(eigenvalues[2]),
        "cov_eigen_ratio_2_1": float(eigen_ratio_2_1),
        "cov_eigen_ratio_3_1": float(eigen_ratio_3_1),
        "cov_eigen_fraction_1": float(eigen_fraction_1),
        "cov_eigen_fraction_2": float(eigen_fraction_2),
        "cov_eigen_fraction_3": float(eigen_fraction_3),

        **calculate_translation_sensitivity(
            points_world, R, t, camera
        ),
    }


def point_quality(point_ids, reconstruction):
    errors = []
    track_lengths = []

    for point_id in point_ids:
        point = reconstruction.points3D[int(point_id)]

        if point.has_error():
            errors.append(float(point.error))

        track_lengths.append(get_track_length(point))

    errors = np.asarray(errors, dtype=float)
    tracks = np.asarray(track_lengths, dtype=float)

    errors = errors[np.isfinite(errors)]
    tracks = tracks[np.isfinite(tracks)]

    return {
        "map_point_error_median": (
            float(np.median(errors)) if len(errors) else np.nan
        ),
        "map_point_error_p90": (
            float(np.percentile(errors, 90)) if len(errors) else np.nan
        ),
        "track_length_median": (
            float(np.median(tracks)) if len(tracks) else np.nan
        ),
        "track_length_mean": (
            float(np.mean(tracks)) if len(tracks) else np.nan
        ),
        "track_length_p10": (
            float(np.percentile(tracks, 10)) if len(tracks) else np.nan
        ),
    }


def correlate(label, key, rows):
    x = np.asarray(
        [r[key] for r in rows], dtype=float
    )
    y = np.asarray(
        [r["position_error_mm"] for r in rows], dtype=float
    )

    valid = np.isfinite(x) & np.isfinite(y)

    if (
        valid.sum() < 4
        or np.std(x[valid]) < 1e-12
        or np.std(y[valid]) < 1e-12
    ):
        print(f"{label:38s} insufficient variation")
        return

    rho, p = spearmanr(x[valid], y[valid])

    print(
        f"{label:38s} "
        f"rho={rho:+.3f}  p={p:.4f}  n={valid.sum()}"
    )


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

print("=" * 75)
print("LOADING COMMON-MAP LOGS AND RECONSTRUCTION")
print("=" * 75)

with LOG_PATH.open("rb") as f:
    logs = pickle.load(f)

loc_logs = logs["loc"]

rec = pycolmap.Reconstruction(str(MAP_PATH))

error_by_name = {}

with ERROR_PATH.open() as f:
    for row in csv.DictReader(f):
        error_by_name[row["image"]] = row

print("Queries:", len(loc_logs))
print("Map images:", len(rec.images))
print("Map points:", len(rec.points3D))


# ------------------------------------------------------------
# Per-query geometry
# ------------------------------------------------------------

rows = []

for query_name, query_log in loc_logs.items():

    if query_name not in error_by_name:
        continue

    cluster = find_best_cluster(query_log)

    if cluster is None:
        print("WARNING: no PnP cluster:", query_name)
        continue

    pnp = cluster["PnP_ret"]

    pose = pnp["cam_from_world"]
    camera = pnp["camera"]

    mask = np.asarray(
        pnp["inlier_mask"], dtype=bool
    )

    point_ids_all = np.asarray(
        cluster["points3D_ids"], dtype=np.int64
    )

    if len(mask) != len(point_ids_all):
        raise RuntimeError(
            f"{query_name}: inlier mask and point IDs differ."
        )

    inlier_ids = point_ids_all[mask]

    valid_ids = [
        int(pid)
        for pid in inlier_ids
        if int(pid) in rec.points3D
    ]

    unique_ids = np.unique(valid_ids)

    if len(unique_ids) < 6:
        print("WARNING: too few unique points:", query_name)
        continue

    points_world = np.asarray([
        rec.points3D[int(pid)].xyz
        for pid in unique_ids
    ], dtype=np.float64)

    geometry = analyze_geometry(
        points_world, rec, pose, camera
    )

    quality = point_quality(
        unique_ids, rec
    )

    error_row = error_by_name[query_name]

    frame = frame_index(query_name)

    row = {
        "image": query_name,
        "frame": frame,
        "position_error_mm": float(
            error_row["common_position_error_mm"]
        ),
        "rotation_error_deg": float(
            error_row["common_rotation_error_deg"]
        ),
        "reported_inliers": int(mask.sum()),
        "unique_3d_points": len(unique_ids),
        "duplicate_3d_correspondences": (
            int(mask.sum()) - len(unique_ids)
        ),
        **geometry,
        **quality,
    }

    rows.append(row)


rows.sort(key=lambda r: r["frame"])

if not rows:
    raise RuntimeError("No valid geometry diagnostics were computed.")


# ------------------------------------------------------------
# Save CSV
# ------------------------------------------------------------

with OUT_PATH.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(rows)


# ------------------------------------------------------------
# Print per-query summary
# ------------------------------------------------------------

print("\n" + "=" * 115)
print("PER-QUERY 3D GEOMETRY")
print("=" * 115)

print(
    f"{'Frame':>6} {'Error':>8} {'N3D':>6} "
    f"{'Depth50':>9} {'Depth10':>9} {'Depth90':>9} "
    f"{'DepthStd':>9} {'XYspread':>10} "
    f"{'Eig2/1':>8} {'Eig3/1':>8}"
)

for r in rows:
    print(
        f"{r['frame']:6d} "
        f"{r['position_error_mm']:8.2f} "
        f"{r['unique_3d_points']:6d} "
        f"{r['depth_median']:9.3f} "
        f"{r['depth_p10']:9.3f} "
        f"{r['depth_p90']:9.3f} "
        f"{r['depth_std']:9.3f} "
        f"{r['lateral_spread']:10.3f} "
        f"{r['cov_eigen_ratio_2_1']:8.3f} "
        f"{r['cov_eigen_ratio_3_1']:8.3f}"
    )


print("\n" + "=" * 115)
print("MAP-POINT QUALITY AND TRANSLATION SENSITIVITY")
print("=" * 115)

print(
    f"{'Frame':>6} {'Track50':>9} {'TrackMean':>10} "
    f"{'MapErr50':>10} {'TransCond':>11} "
    f"{'TransMinSV':>12} {'SensX':>10} {'SensY':>10} {'SensZ':>10}"
)

for r in rows:
    print(
        f"{r['frame']:6d} "
        f"{r['track_length_median']:9.2f} "
        f"{r['track_length_mean']:10.2f} "
        f"{r['map_point_error_median']:10.4f} "
        f"{r['translation_jacobian_condition']:11.2f} "
        f"{r['translation_sigma_min']:12.2f} "
        f"{r['translation_sensitivity_x']:10.2f} "
        f"{r['translation_sensitivity_y']:10.2f} "
        f"{r['translation_sensitivity_z']:10.2f}"
    )


# ------------------------------------------------------------
# Correlations
# ------------------------------------------------------------

metrics = [
    ("Unique 3D points", "unique_3d_points"),
    ("Median depth", "depth_median"),
    ("Depth standard deviation", "depth_std"),
    ("Depth relative spread", "depth_relative_spread"),
    ("Depth interquartile range", "depth_iqr"),
    ("Lateral point spread", "lateral_spread"),
    ("Camera X spread", "camera_x_std"),
    ("Camera Y spread", "camera_y_std"),
    ("Camera Z spread", "camera_z_std"),
    ("3D eigenvalue ratio 2/1", "cov_eigen_ratio_2_1"),
    ("3D eigenvalue ratio 3/1", "cov_eigen_ratio_3_1"),
    ("Track length median", "track_length_median"),
    ("Map point error median", "map_point_error_median"),
    ("Translation Jacobian condition", "translation_jacobian_condition"),
    ("Translation minimum singular value", "translation_sigma_min"),
    ("Translation sensitivity X", "translation_sensitivity_x"),
    ("Translation sensitivity Y", "translation_sensitivity_y"),
    ("Translation sensitivity Z", "translation_sensitivity_z"),
]

regions = {
    "ALL QUERIES": rows,
    "CONTROL": [
        r for r in rows if 500 <= r["frame"] <= 530
    ],
    "BEFORE GAP": [
        r for r in rows if 1440 <= r["frame"] <= 1470
    ],
    "AFTER GAP": [
        r for r in rows if 1615 <= r["frame"] <= 1650
    ],
}

for region_name, subset in regions.items():
    print("\n" + "=" * 75)
    print(f"{region_name} (n={len(subset)})")
    print("=" * 75)

    for label, key in metrics:
        correlate(label, key, subset)


print("\n" + "=" * 75)
print("SAVED:", OUT_PATH)
print("3D GEOMETRY DIAGNOSTIC COMPLETED")
print("=" * 75)
