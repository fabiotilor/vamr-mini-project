import pickle
import numpy as np
import pandas as pd
import pycolmap

from scipy.spatial.transform import Rotation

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

QUERY = "frame_0000001527.png"
OUTPUT = "data/01_peanuts_light/hloc/frame_1527_reprojection_residuals.csv"


def project_points(camera, R_cw, t_cw, points3D):
    """Project world/map points using the supplied camera pose."""
    points_camera = (R_cw @ points3D.T).T + t_cw
    depths = points_camera[:, 2]

    valid = depths > 1e-8
    projected = np.full((len(points3D), 2), np.nan)

    if np.any(valid):
        projected[valid] = camera.img_from_cam(
            np.ascontiguousarray(
                points_camera[valid],
                dtype=np.float64,
            )
        )

    return projected, valid


def describe_residuals(name, residuals):
    residuals = residuals[np.all(np.isfinite(residuals), axis=1)]
    errors = np.linalg.norm(residuals, axis=1)

    print(f"\n{name}")
    print(f"  Count:             {len(errors)}")
    print(f"  Median magnitude:  {np.median(errors):.3f} px")
    print(f"  Mean magnitude:    {np.mean(errors):.3f} px")
    print(f"  P90 magnitude:     {np.percentile(errors, 90):.3f} px")
    print(f"  P95 magnitude:     {np.percentile(errors, 95):.3f} px")
    print(f"  Mean residual:     {np.mean(residuals, axis=0)}")
    print(f"  Median residual:   {np.median(residuals, axis=0)}")
    print(f"  Residual std:      {np.std(residuals, axis=0)}")

    # Directional coherence: 1 means residuals point in the same direction.
    norms = np.linalg.norm(residuals, axis=1)
    nonzero = norms > 1e-8
    unit_vectors = residuals[nonzero] / norms[nonzero, None]

    if len(unit_vectors):
        coherence = np.linalg.norm(np.mean(unit_vectors, axis=0))
        print(f"  Directional coherence: {coherence:.3f}")


print("Loading logs and reconstruction...")

with LOGS_PATH.open("rb") as f:
    logs = pickle.load(f)

rec = pycolmap.Reconstruction(str(MAP))

# Load timestamps and ground truth.
rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

# Extract map camera centres.
map_centers = []
map_indices = []

for image in rec.images.values():
    pose = image.cam_from_world()
    R_wc = pose.rotation.matrix().T
    center = -R_wc @ np.asarray(pose.translation)

    map_centers.append(center)
    map_indices.append(frame_index(image.name))

map_centers = np.asarray(map_centers)
map_indices = np.asarray(map_indices)

# Fit the same global map-to-GT Sim(3).
map_gt_positions, _ = interpolate_gt(
    map_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale, R_align, translation = umeyama_alignment(
    map_centers,
    map_gt_positions,
)

print(f"Sim(3) scale: {scale:.9f}")

# Obtain the query GT pose.
query_index = frame_index(QUERY)

gt_position, gt_rotation = interpolate_gt(
    np.array([query_index]),
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

gt_position = gt_position[0]
gt_rotation = gt_rotation[0]

# Convert GT pose into map coordinates.
C_gt_map = R_align.T @ (gt_position - translation) / scale
R_wc_gt_map = R_align.T @ gt_rotation

R_cw_gt_map = R_wc_gt_map.T
t_cw_gt_map = -R_cw_gt_map @ C_gt_map

# Reconstruct the exact deduplicated correspondence set.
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

# Re-estimate PnP using the same configuration.
camera = cluster["PnP_ret"]["camera"]

ret = pycolmap.estimate_and_refine_absolute_pose(
    points2D,
    points3D,
    camera,
    estimation_options=make_estimation_options(),
)

if ret is None:
    raise RuntimeError("PnP failed.")

pnp_pose = ret["cam_from_world"]
R_cw_pnp = pnp_pose.rotation.matrix()
t_cw_pnp = np.asarray(pnp_pose.translation)

inlier_mask = np.asarray(ret["inlier_mask"], dtype=bool)

print(f"\nQuery: {QUERY}")
print(f"Correspondences: {len(points2D)}")
print(f"PnP inliers: {inlier_mask.sum()}")
print(f"Rejected ambiguous keypoints: {tied}")

# Project all correspondences under both poses.
proj_pnp, valid_pnp = project_points(
    camera, R_cw_pnp, t_cw_pnp, points3D
)

proj_gt, valid_gt = project_points(
    camera, R_cw_gt_map, t_cw_gt_map, points3D
)

residual_pnp = proj_pnp - points2D
residual_gt = proj_gt - points2D

valid_both = valid_pnp & valid_gt
inliers_valid = inlier_mask & valid_both

print("\nVALIDITY")
print(f"  PnP points in front of camera: {valid_pnp.sum()}/{len(points2D)}")
print(f"  GT points in front of camera:  {valid_gt.sum()}/{len(points2D)}")
print(f"  Inliers valid under both:      {inliers_valid.sum()}")

# Summarize all correspondences and PnP inliers.
describe_residuals(
    "PNP RESIDUALS, ALL CORRESPONDENCES",
    residual_pnp[valid_pnp],
)

describe_residuals(
    "GT RESIDUALS, ALL CORRESPONDENCES",
    residual_gt[valid_gt],
)

describe_residuals(
    "PNP RESIDUALS, PNP INLIERS",
    residual_pnp[inliers_valid],
)

describe_residuals(
    "GT RESIDUALS, SAME PNP INLIERS",
    residual_gt[inliers_valid],
)

# Compare residual vectors directly.
delta = residual_gt[inliers_valid] - residual_pnp[inliers_valid]

describe_residuals(
    "GT MINUS PNP RESIDUAL VECTORS, PNP INLIERS",
    delta,
)

# Save per-correspondence details.
rows = []

for i in range(len(points2D)):
    pnp_error = (
        np.linalg.norm(residual_pnp[i])
        if valid_pnp[i] else np.nan
    )
    gt_error = (
        np.linalg.norm(residual_gt[i])
        if valid_gt[i] else np.nan
    )

    rows.append({
        "correspondence_index": i,
        "query_x": points2D[i, 0],
        "query_y": points2D[i, 1],
        "pnp_inlier": bool(inlier_mask[i]),
        "pnp_projected_x": proj_pnp[i, 0],
        "pnp_projected_y": proj_pnp[i, 1],
        "pnp_residual_x": residual_pnp[i, 0],
        "pnp_residual_y": residual_pnp[i, 1],
        "pnp_error_px": pnp_error,
        "gt_projected_x": proj_gt[i, 0],
        "gt_projected_y": proj_gt[i, 1],
        "gt_residual_x": residual_gt[i, 0],
        "gt_residual_y": residual_gt[i, 1],
        "gt_error_px": gt_error,
        "gt_minus_pnp_x": residual_gt[i, 0] - residual_pnp[i, 0],
        "gt_minus_pnp_y": residual_gt[i, 1] - residual_pnp[i, 1],
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT, index=False)

# Print the inliers with the largest GT reprojection errors.
inlier_df = df[df["pnp_inlier"]].sort_values(
    "gt_error_px",
    ascending=False,
)

print("\nLARGEST GT REPROJECTION ERRORS AMONG PNP INLIERS")
print(
    f"{'IDX':>5} {'QUERY X':>9} {'QUERY Y':>9} "
    f"{'PNP ERR':>9} {'GT ERR':>9} "
    f"{'GT DX':>9} {'GT DY':>9}"
)
print("-" * 65)

for _, row in inlier_df.head(20).iterrows():
    print(
        f"{int(row['correspondence_index']):5d} "
        f"{row['query_x']:9.1f} "
        f"{row['query_y']:9.1f} "
        f"{row['pnp_error_px']:9.2f} "
        f"{row['gt_error_px']:9.2f} "
        f"{row['gt_residual_x']:9.2f} "
        f"{row['gt_residual_y']:9.2f}"
    )

print(f"\nSaved detailed residuals to: {OUTPUT}")
