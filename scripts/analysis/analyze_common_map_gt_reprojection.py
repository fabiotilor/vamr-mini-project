#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

import run_leaveout_localization as runner


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
HLOC = DATA / "hloc"

MAP_DIR = DATA / "reconstruction_superpoint_common"
FULL_MAP_DIR = DATA / "reconstruction_superpoint"
OUTPUT = HLOC / "full_coverage_no_query"

LOG_PATH = OUTPUT / "localization_results.txt_logs.pkl"
ERROR_PATH = OUTPUT / "common_map_comparison.csv"

RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

OUT_PATH = OUTPUT / "gt_reprojection_comparison.csv"

# Previously estimated common camera-frame orientation correction.
COMMON_ROTATION_VECTOR_DEG = np.array([
    -1.598453,
    1.457128,
    0.308884,
])


def load_map_poses(path):
    rec = pycolmap.Reconstruction(str(path))
    poses = {}

    for image in rec.images.values():
        pose = image.cam_from_world()
        R_cw = pose.rotation.matrix()
        t_cw = np.asarray(pose.translation)

        poses[image.name] = {
            "center": -R_cw.T @ t_cw,
            "rotation_wc": R_cw.T,
        }

    return rec, poses


def rotation_matrix(value):
    if hasattr(value, "as_matrix"):
        return value.as_matrix()
    return np.asarray(value, dtype=float)


def project_points(points3D, R_cw, t_cw, camera_params):
    """
    Project 3D points using COLMAP OPENCV parameters:
    fx, fy, cx, cy, k1, k2, p1, p2.
    """
    params = np.asarray(camera_params, dtype=float)

    if len(params) != 8:
        raise RuntimeError(
            f"Expected 8 OPENCV parameters, got {len(params)}: {params}"
        )

    fx, fy, cx, cy, k1, k2, p1, p2 = params

    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ])

    distortion = np.array([k1, k2, p1, p2])

    rvec, _ = cv2.Rodrigues(np.asarray(R_cw, dtype=float))
    tvec = np.asarray(t_cw, dtype=float).reshape(3, 1)

    projected, _ = cv2.projectPoints(
        np.asarray(points3D, dtype=float),
        rvec,
        tvec,
        K,
        distortion,
    )

    return projected.reshape(-1, 2)


def residual_statistics(observed, projected):
    residual = observed - projected
    norms = np.linalg.norm(residual, axis=1)

    return {
        "median": float(np.median(norms)),
        "mean": float(np.mean(norms)),
        "p90": float(np.percentile(norms, 90)),
        "median_dx": float(np.median(residual[:, 0])),
        "median_dy": float(np.median(residual[:, 1])),
        "mean_dx": float(np.mean(residual[:, 0])),
        "mean_dy": float(np.mean(residual[:, 1])),
    }


# ------------------------------------------------------------
# Load logs and reconstructions
# ------------------------------------------------------------

print("=" * 75)
print("LOADING LOGS AND RECONSTRUCTIONS")
print("=" * 75)

with LOG_PATH.open("rb") as f:
    logs = pickle.load(f)

loc_logs = logs["loc"]

new_rec, new_poses = load_map_poses(MAP_DIR)
full_rec, full_poses = load_map_poses(FULL_MAP_DIR)

print(f"Queries: {len(loc_logs)}")
print(f"Common map images: {len(new_poses)}")
print(f"Original full map images: {len(full_poses)}")
print(f"Common map 3D points: {len(new_rec.points3D)}")


# ------------------------------------------------------------
# Compose the same map -> GT transformation used in evaluation
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("COMPUTING COMMON MAP -> GT TRANSFORMATION")
print("=" * 75)

shared_names = sorted(set(new_poses) & set(full_poses))

new_centers = np.array([
    new_poses[name]["center"] for name in shared_names
])

full_centers = np.array([
    full_poses[name]["center"] for name in shared_names
])

scale_new_full, R_new_full, t_new_full = (
    runner.umeyama_alignment(new_centers, full_centers)
)

rgb_ts = np.loadtxt(
    RGB_TIMESTAMPS,
    dtype=np.int64,
) / 1e6

gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

full_indices = np.array([
    runner.frame_index(name) for name in shared_names
])

full_gt_positions, _ = runner.interpolate_gt(
    full_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale_full_gt, R_full_gt, t_full_gt = (
    runner.umeyama_alignment(
        full_centers,
        full_gt_positions,
    )
)

# Composition:
# X_gt = scale_map_gt * R_map_gt @ X_map + t_map_gt

scale_map_gt = scale_full_gt * scale_new_full
R_map_gt = R_full_gt @ R_new_full

t_map_gt = (
    scale_full_gt * (R_full_gt @ t_new_full)
    + t_full_gt
)

print(f"Shared cameras used for alignment: {len(shared_names)}")
print(f"Map-to-GT scale: {scale_map_gt:.9f}")


# ------------------------------------------------------------
# Load query GT poses
# ------------------------------------------------------------

query_names = sorted(
    loc_logs.keys(),
    key=runner.frame_index,
)

query_indices = np.array([
    runner.frame_index(name) for name in query_names
])

query_gt_positions, query_gt_rotations = runner.interpolate_gt(
    query_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

R0_inv = Rotation.from_rotvec(
    np.deg2rad(COMMON_ROTATION_VECTOR_DEG)
).inv().as_matrix()


# ------------------------------------------------------------
# Load previously computed position errors
# ------------------------------------------------------------

with ERROR_PATH.open() as f:
    error_rows = {
        row["image"]: row
        for row in csv.DictReader(f)
    }


# ------------------------------------------------------------
# Evaluate same inlier correspondences under three poses
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("SAME-INLIER REPROJECTION COMPARISON")
print("=" * 75)

rows = []

for i, query_name in enumerate(query_names):
    query_log = loc_logs[query_name]

    candidates = [
        cluster
        for cluster in query_log.get("log_clusters", [])
        if isinstance(cluster.get("PnP_ret"), dict)
        and cluster["PnP_ret"].get("cam_from_world") is not None
        and cluster["PnP_ret"].get("inlier_mask") is not None
    ]

    if not candidates:
        print(f"WARNING: no valid PnP cluster for {query_name}")
        continue

    cluster = max(
        candidates,
        key=lambda c: int(c["PnP_ret"].get("num_inliers", 0)),
    )

    pnp = cluster["PnP_ret"]

    mask = np.asarray(pnp["inlier_mask"], dtype=bool)
    points3D_ids = np.asarray(cluster["points3D_ids"])
    observed = np.asarray(cluster["keypoints_query"], dtype=float)

    if not (
        len(mask) == len(points3D_ids) == len(observed)
    ):
        raise RuntimeError(
            f"{query_name}: correspondence array length mismatch"
        )

    inlier_ids = points3D_ids[mask]
    observed = observed[mask]

    # Retrieve exactly the 3D points used by PnP.
    points3D = np.array([
        new_rec.points3D[int(point_id)].xyz
        for point_id in inlier_ids
    ])

    # PnP pose in common-map coordinates.
    pnp_pose = pnp["cam_from_world"]
    R_cw_pnp = pnp_pose.rotation.matrix()
    t_cw_pnp = np.asarray(pnp_pose.translation)

    # The same calibrated camera is used for all three projections.
    camera = pnp["camera"]
    camera_params = np.asarray(camera.params)

    # 1. PnP projection.
    projected_pnp = project_points(
        points3D,
        R_cw_pnp,
        t_cw_pnp,
        camera_params,
    )

    # GT pose in the GT world coordinate system.
    C_gt = np.asarray(query_gt_positions[i], dtype=float)
    R_gt_wc = rotation_matrix(query_gt_rotations[i])

    # 2. Original GT orientation, transformed into common-map frame.
    R_gt_wc_map = R_map_gt.T @ R_gt_wc

    C_gt_map = (
        R_map_gt.T @ (C_gt - t_map_gt)
    ) / scale_map_gt

    R_cw_gt = R_gt_wc_map.T
    t_cw_gt = -R_cw_gt @ C_gt_map

    projected_gt = project_points(
        points3D,
        R_cw_gt,
        t_cw_gt,
        camera_params,
    )

    # 3. GT with the previously estimated camera-frame rotation correction.
    R_gt_wc_corrected = R_gt_wc @ R0_inv
    R_gt_wc_corrected_map = R_map_gt.T @ R_gt_wc_corrected

    R_cw_gt_corrected = R_gt_wc_corrected_map.T
    t_cw_gt_corrected = -R_cw_gt_corrected @ C_gt_map

    projected_gt_corrected = project_points(
        points3D,
        R_cw_gt_corrected,
        t_cw_gt_corrected,
        camera_params,
    )

    stats_pnp = residual_statistics(observed, projected_pnp)
    stats_gt = residual_statistics(observed, projected_gt)
    stats_corrected = residual_statistics(
        observed,
        projected_gt_corrected,
    )

    error_row = error_rows[query_name]

    position_error = float(
        error_row["common_position_error_mm"]
    )

    rotation_error = float(
        error_row["common_rotation_error_deg"]
    )

    rows.append({
        "image": query_name,
        "frame": runner.frame_index(query_name),
        "position_error_mm": position_error,
        "rotation_error_deg": rotation_error,
        "num_inliers": len(observed),

        "pnp_median_px": stats_pnp["median"],
        "pnp_mean_px": stats_pnp["mean"],
        "pnp_p90_px": stats_pnp["p90"],

        "gt_median_px": stats_gt["median"],
        "gt_mean_px": stats_gt["mean"],
        "gt_p90_px": stats_gt["p90"],
        "gt_median_dx": stats_gt["median_dx"],
        "gt_median_dy": stats_gt["median_dy"],

        "corrected_gt_median_px": stats_corrected["median"],
        "corrected_gt_mean_px": stats_corrected["mean"],
        "corrected_gt_p90_px": stats_corrected["p90"],
        "corrected_gt_median_dx": stats_corrected["median_dx"],
        "corrected_gt_median_dy": stats_corrected["median_dy"],
    })


# ------------------------------------------------------------
# Save and report
# ------------------------------------------------------------

if not rows:
    raise RuntimeError("No valid query reprojection results.")

with OUT_PATH.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(rows)

print(
    f"\n{'Frame':>6} {'Pos mm':>8} {'Inl':>5} "
    f"{'PnP px':>8} {'GT px':>8} {'GT corr':>9} "
    f"{'GT dx':>8} {'GT dy':>8}"
)

for row in rows:
    print(
        f"{row['frame']:6d} "
        f"{row['position_error_mm']:8.2f} "
        f"{row['num_inliers']:5d} "
        f"{row['pnp_median_px']:8.2f} "
        f"{row['gt_median_px']:8.2f} "
        f"{row['corrected_gt_median_px']:9.2f} "
        f"{row['gt_median_dx']:8.2f} "
        f"{row['gt_median_dy']:8.2f}"
    )


def report_group(label, subset):
    print(f"\n{label} (n={len(subset)})")

    for key, description in [
        ("pnp_median_px", "PnP median reprojection"),
        ("gt_median_px", "Original GT median reprojection"),
        ("corrected_gt_median_px", "Corrected GT median reprojection"),
        ("position_error_mm", "Position error"),
    ]:
        values = np.array([r[key] for r in subset], dtype=float)

        print(
            f"  {description:38s}"
            f" median={np.median(values):8.3f}"
            f" mean={np.mean(values):8.3f}"
        )


report_group("ALL QUERIES", rows)
report_group(
    "CONTROL",
    [r for r in rows if 500 <= r["frame"] <= 530],
)
report_group(
    "BEFORE GAP",
    [r for r in rows if 1440 <= r["frame"] <= 1470],
)
report_group(
    "AFTER GAP",
    [r for r in rows if 1615 <= r["frame"] <= 1650],
)

print(f"\nSaved: {OUT_PATH}")
print("Reprojection comparison completed.")
