import csv
import numpy as np
import pandas as pd
import pickle
import pycolmap

from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from evaluate_deduplicated_pnp import (
    MAP,
    LOGS_PATH,
    RGB_TIMESTAMPS,
    GROUND_TRUTH,
    frame_index,
    interpolate_gt,
    umeyama_alignment,
    build_candidates,
    select_correspondences,
    make_estimation_options,
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

QUERY = "frame_0000001527.png"

REFERENCE_CSV = (
    "data/01_peanuts_light/hloc/reference_pose_consistency/"
    "reference_pose_consistency.csv"
)

OUTPUT_CSV = (
    "data/01_peanuts_light/hloc/"
    "systematic_position_error_vectors.csv"
)

# Robust rotation mean from the 1-degree Huber estimate.
# This is a rotation vector in degrees, using the same convention
# as relative_camera_rotvec in the reference consistency CSV.
COMMON_ROTATION_VECTOR_DEG = np.array([
    -1.598453,
     1.457128,
     0.308884,
], dtype=np.float64)


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def camera_center_and_rotation(image):
    """Return camera centre and camera-to-world rotation."""
    pose = image.cam_from_world()
    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation, dtype=np.float64)

    R_wc = R_cw.T
    C = -R_wc @ t_cw

    return C, R_wc


def project_points(camera, R_wc, C, points3D):
    """Project map-coordinate 3D points using a camera-to-world pose."""
    R_cw = R_wc.T
    t_cw = -R_cw @ C

    points_camera = (R_cw @ points3D.T).T + t_cw
    valid = points_camera[:, 2] > 1e-8

    projected = np.full((len(points3D), 2), np.nan)

    if np.any(valid):
        projected[valid] = camera.img_from_cam(
            np.ascontiguousarray(
                points_camera[valid],
                dtype=np.float64,
            )
        )

    return projected, valid


def project_points_cw(camera, R_cw, t_cw, points3D):
    """Project map-coordinate points using a world-to-camera pose."""
    points_camera = (R_cw @ points3D.T).T + t_cw
    valid = points_camera[:, 2] > 1e-8

    projected = np.full((len(points3D), 2), np.nan)

    if np.any(valid):
        projected[valid] = camera.img_from_cam(
            np.ascontiguousarray(
                points_camera[valid],
                dtype=np.float64,
            )
        )

    return projected, valid


def describe_residuals(name, observed, projected, mask=None):
    """Summarize observed-minus-projected image residuals."""
    valid = np.all(np.isfinite(projected), axis=1)

    if mask is not None:
        valid &= mask

    residuals = observed[valid] - projected[valid]

    if len(residuals) == 0:
        print(f"\n{name}: no valid points")
        return

    magnitudes = np.linalg.norm(residuals, axis=1)

    print(f"\n{name}")
    print(f"  Count:            {len(residuals)}")
    print(f"  Median magnitude: {np.median(magnitudes):.3f} px")
    print(f"  Mean magnitude:   {np.mean(magnitudes):.3f} px")
    print(f"  P90 magnitude:    {np.percentile(magnitudes, 90):.3f} px")
    print(f"  P95 magnitude:    {np.percentile(magnitudes, 95):.3f} px")
    print(f"  Mean residual:    {np.mean(residuals, axis=0)}")
    print(f"  Median residual:  {np.median(residuals, axis=0)}")
    print(f"  Residual std:     {np.std(residuals, axis=0)}")


def vector_stats(name, vectors):
    """Print component and magnitude statistics for 3D vectors."""
    vectors = np.asarray(vectors, dtype=np.float64)
    magnitudes = np.linalg.norm(vectors, axis=1)

    print(f"\n{name}")
    print(f"  Count: {len(vectors)}")
    print(
        "  Mean vector:   "
        + np.array2string(np.mean(vectors, axis=0), precision=3)
    )
    print(
        "  Median vector: "
        + np.array2string(np.median(vectors, axis=0), precision=3)
    )
    print(
        "  Std vector:    "
        + np.array2string(np.std(vectors, axis=0), precision=3)
    )
    print(f"  Median magnitude: {np.median(magnitudes):.3f} mm")
    print(f"  Mean magnitude:   {np.mean(magnitudes):.3f} mm")
    print(f"  P90 magnitude:    {np.percentile(magnitudes, 90):.3f} mm")
    print(f"  P95 magnitude:    {np.percentile(magnitudes, 95):.3f} mm")
    print(f"  Max magnitude:    {np.max(magnitudes):.3f} mm")

    if np.mean(magnitudes) > 1e-10:
        unit = vectors / np.maximum(magnitudes[:, None], 1e-10)
        coherence = np.linalg.norm(np.mean(unit, axis=0))
        print(f"  Directional coherence: {coherence:.4f}")


def spearman_report(name, x, y):
    result = spearmanr(x, y, nan_policy="omit")
    print(
        f"  {name}: rho={result.statistic:.4f}, "
        f"p={result.pvalue:.4g}"
    )


# ------------------------------------------------------------
# Load reconstruction and GT
# ------------------------------------------------------------

print("Loading SuperPoint reconstruction...")
rec = pycolmap.Reconstruction(str(MAP))

print("Loading localization logs...")
with LOGS_PATH.open("rb") as f:
    logs = pickle.load(f)

print("Loading ground truth...")
rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])


# ------------------------------------------------------------
# Extract reference camera poses and fit global Sim(3)
# ------------------------------------------------------------

names = []
indices = []
map_centers = []
map_rotations = []

for image in rec.images.values():
    C, R_wc = camera_center_and_rotation(image)

    names.append(image.name)
    indices.append(frame_index(image.name))
    map_centers.append(C)
    map_rotations.append(R_wc)

names = np.asarray(names)
indices = np.asarray(indices, dtype=int)
map_centers = np.asarray(map_centers, dtype=np.float64)
map_rotations = np.asarray(map_rotations, dtype=np.float64)

order = np.argsort(indices)

names = names[order]
indices = indices[order]
map_centers = map_centers[order]
map_rotations = map_rotations[order]

gt_positions_at_map, gt_rotations_at_map = interpolate_gt(
    indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale, R_align, translation = umeyama_alignment(
    map_centers,
    gt_positions_at_map,
)

print("\nGLOBAL ALIGNMENT")
print(f"  Registered images: {len(names)}")
print(f"  Map points:        {len(rec.points3D)}")
print(f"  Sim(3) scale:      {scale:.9f}")

gt_centers_map = (
    R_align.T @ (gt_positions_at_map - translation).T
).T / scale

gt_rotations_map = np.asarray([
    R_align.T @ R
    for R in gt_rotations_at_map
])

# Common rotation offset.
R0 = Rotation.from_rotvec(
    np.deg2rad(COMMON_ROTATION_VECTOR_DEG)
)

print("\nCOMMON CAMERA-FRAME ROTATION")
print("  Rotation vector (degrees):", COMMON_ROTATION_VECTOR_DEG)
print(f"  Rotation magnitude: {np.degrees(R0.magnitude()):.6f} deg")


# ------------------------------------------------------------
# Reference position-error vectors
# ------------------------------------------------------------

# Define the error as MAP minus GT.
# Multiplying by scale converts map units to metric units.
position_error_map_m = (
    map_centers - gt_centers_map
) * scale

# Express the same physical vector in the GT camera frame.
position_error_gt_camera_m = np.asarray([
    R_gt.T @ error
    for R_gt, error in zip(gt_rotations_map, position_error_map_m)
])

# Also express it in the reconstructed map camera frame.
position_error_map_camera_m = np.asarray([
    R_map.T @ error
    for R_map, error in zip(map_rotations, position_error_map_m)
])

position_error_world_mm = position_error_map_m * 1000.0
position_error_gt_camera_mm = position_error_gt_camera_m * 1000.0
position_error_map_camera_mm = position_error_map_camera_m * 1000.0

vector_stats(
    "REFERENCE POSITION ERROR, WORLD/MAP COORDINATES (MAP - GT)",
    position_error_world_mm,
)

vector_stats(
    "REFERENCE POSITION ERROR, GT CAMERA COORDINATES",
    position_error_gt_camera_mm,
)

vector_stats(
    "REFERENCE POSITION ERROR, MAP CAMERA COORDINATES",
    position_error_map_camera_mm,
)

reference_df = pd.read_csv(REFERENCE_CSV)

# Match rows by frame index rather than relying on CSV ordering.
reference_df = reference_df.set_index("frame_index").loc[indices].reset_index()

print("\nPOSITION ERROR CORRELATIONS")
spearman_report(
    "Position magnitude vs number of 3D observations",
    np.linalg.norm(position_error_world_mm, axis=1),
    reference_df["num_3d_observations"].to_numpy(),
)

spearman_report(
    "Position magnitude vs frame index",
    np.linalg.norm(position_error_world_mm, axis=1),
    indices,
)

spearman_report(
    "Position magnitude vs rotation residual",
    np.linalg.norm(position_error_world_mm, axis=1),
    pd.read_csv(
        "data/01_peanuts_light/hloc/reference_pose_consistency/"
        "reference_rotation_offset_residuals.csv"
    ).set_index("frame_index").loc[indices]["residual_angle_deg"].to_numpy(),
)

# Write vector-level CSV.
output_rows = []

for i in range(len(indices)):
    row = {
        "image": names[i],
        "frame_index": int(indices[i]),
        "num_3d_observations": int(
            reference_df.iloc[i]["num_3d_observations"]
        ),
        "position_error_magnitude_mm": float(
            np.linalg.norm(position_error_world_mm[i])
        ),
    }

    for j, axis in enumerate("xyz"):
        row[f"position_error_world_{axis}_mm"] = float(
            position_error_world_mm[i, j]
        )
        row[f"position_error_gt_camera_{axis}_mm"] = float(
            position_error_gt_camera_mm[i, j]
        )
        row[f"position_error_map_camera_{axis}_mm"] = float(
            position_error_map_camera_mm[i, j]
        )

    output_rows.append(row)

pd.DataFrame(output_rows).to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved reference position vectors: {OUTPUT_CSV}")


# ------------------------------------------------------------
# Query 1527: reconstruct PnP and compare exact rotations
# ------------------------------------------------------------

print("\n" + "=" * 68)
print(f"QUERY ANALYSIS: {QUERY}")
print("=" * 68)

query_index = frame_index(QUERY)

gt_position, gt_rotation = interpolate_gt(
    np.array([query_index]),
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

gt_position = gt_position[0]
R_gt_wc_world = gt_rotation[0]

# Transform GT pose into map coordinates.
C_gt_map = R_align.T @ (gt_position - translation) / scale
R_gt_wc_map = R_align.T @ R_gt_wc_world

entry = logs["loc"][QUERY]
cluster = entry["log_clusters"][entry["best_cluster"]]

candidates, keypoint_xy = build_candidates(cluster)

points2D, points3D, support, tied = select_correspondences(
    candidates,
    keypoint_xy,
    rec,
    min_support=1,
)

points2D = np.asarray(points2D, dtype=np.float64)
points3D = np.asarray(points3D, dtype=np.float64)

camera = cluster["PnP_ret"]["camera"]

ret = pycolmap.estimate_and_refine_absolute_pose(
    points2D,
    points3D,
    camera,
    estimation_options=make_estimation_options(),
)

if ret is None:
    raise RuntimeError("PnP failed for query.")

pnp_pose = ret["cam_from_world"]
R_pnp_cw = pnp_pose.rotation.matrix()
t_pnp_cw = np.asarray(pnp_pose.translation, dtype=np.float64)
R_pnp_wc = R_pnp_cw.T
C_pnp_map = -R_pnp_wc @ t_pnp_cw

inlier_mask = np.asarray(ret["inlier_mask"], dtype=bool)

print(f"  Correspondences: {len(points2D)}")
print(f"  PnP inliers:     {inlier_mask.sum()}")
print(f"  Rejected ties:   {tied}")

# Exact relative rotation, same convention as reference CSV:
# R_relative = R_map_camera_to_world.T @ R_GT_camera_to_world
R_query_relative = R_pnp_wc.T @ R_gt_wc_map
query_relative_rotation = Rotation.from_matrix(R_query_relative)

query_relative_rotvec_deg = np.degrees(
    query_relative_rotation.as_rotvec()
)

# Exact geodesic difference from the common rotation.
query_offset_deviation = (
    R0.inv() * query_relative_rotation
)

print("\nQUERY RELATIVE ROTATION")
print("  Relative rotvec (degrees):", query_relative_rotvec_deg)
print(
    "  Relative rotation magnitude: "
    f"{np.degrees(query_relative_rotation.magnitude()):.6f} deg"
)
print(
    "  Deviation from common offset: "
    f"{np.degrees(query_offset_deviation.magnitude()):.6f} deg"
)

# Position discrepancy, expressed in metric units.
query_position_error_map_mm = (C_pnp_map - C_gt_map) * scale * 1000.0

query_position_error_gt_camera_mm = (
    R_gt_wc_map.T @ ((C_pnp_map - C_gt_map) * scale) * 1000.0
)

print("\nQUERY POSITION DISCREPANCY (PNP - GT)")
print("  Map/world vector (mm):", query_position_error_map_mm)
print("  GT camera vector (mm):", query_position_error_gt_camera_mm)
print(
    "  Magnitude: "
    f"{np.linalg.norm(query_position_error_map_mm):.3f} mm"
)


# ------------------------------------------------------------
# Query reprojection: PnP vs original GT vs corrected GT
# ------------------------------------------------------------

# PnP projection.
proj_pnp, valid_pnp = project_points_cw(
    camera,
    R_pnp_cw,
    t_pnp_cw,
    points3D,
)

# Original GT projection.
proj_gt, valid_gt = project_points(
    camera,
    R_gt_wc_map,
    C_gt_map,
    points3D,
)

# Apply inverse common camera-frame rotation to GT orientation.
# Keep the GT camera centre unchanged.
R_gt_wc_corrected = R_gt_wc_map @ R0.inv().as_matrix()

proj_gt_corrected, valid_gt_corrected = project_points(
    camera,
    R_gt_wc_corrected,
    C_gt_map,
    points3D,
)

print("\nQUERY REPROJECTION COMPARISON")
describe_residuals(
    "PnP reprojection",
    points2D,
    proj_pnp,
)

describe_residuals(
    "Original GT reprojection",
    points2D,
    proj_gt,
)

describe_residuals(
    "Common-rotation-corrected GT reprojection",
    points2D,
    proj_gt_corrected,
)

describe_residuals(
    "PnP reprojection on PnP inliers",
    points2D,
    proj_pnp,
    inlier_mask,
)

describe_residuals(
    "Original GT reprojection on PnP inliers",
    points2D,
    proj_gt,
    inlier_mask,
)

describe_residuals(
    "Corrected GT reprojection on PnP inliers",
    points2D,
    proj_gt_corrected,
    inlier_mask,
)

# Also compare the corrected GT orientation with PnP.
R_corrected_relative = R_pnp_wc.T @ R_gt_wc_corrected
corrected_rotation_error = Rotation.from_matrix(
    R_corrected_relative
)

print("\nAFTER COMMON ROTATION CORRECTION")
print(
    "  PnP vs corrected GT rotation: "
    f"{np.degrees(corrected_rotation_error.magnitude()):.6f} deg"
)
print(
    "  Camera centre difference remains: "
    f"{np.linalg.norm(query_position_error_map_mm):.3f} mm"
)

print("\nFinished.")
