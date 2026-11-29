import pickle
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from evaluate_deduplicated_pnp import (
    MAP, LOGS_PATH, RGB_TIMESTAMPS, GROUND_TRUTH,
    frame_index, interpolate_gt, umeyama_alignment,
    build_candidates, select_correspondences, make_estimation_options,
)

QUERY = "frame_0000001527.png"

with LOGS_PATH.open("rb") as f:
    logs = pickle.load(f)

rec = pycolmap.Reconstruction(str(MAP))

rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

# Map camera poses.
map_names, map_indices, map_centers, map_rotations = [], [], [], []

for image in rec.images.values():
    pose = image.cam_from_world()
    R_wc = pose.rotation.matrix().T
    center = -R_wc @ np.asarray(pose.translation)

    map_names.append(image.name)
    map_indices.append(frame_index(image.name))
    map_centers.append(center)
    map_rotations.append(R_wc)

map_indices = np.asarray(map_indices)
map_centers = np.asarray(map_centers)
map_rotations = np.asarray(map_rotations)

map_gt_positions, _ = interpolate_gt(
    map_indices, rgb_ts, gt_ts, gt_positions, gt_rotations
)

scale, R_align, translation = umeyama_alignment(
    map_centers, map_gt_positions
)

# Query GT pose in map coordinates.
query_index = frame_index(QUERY)
gt_position, gt_rotation = interpolate_gt(
    np.array([query_index]), rgb_ts, gt_ts, gt_positions, gt_rotations
)

gt_position = gt_position[0]
gt_rotation = gt_rotation[0]

gt_center_map = R_align.T @ (gt_position - translation) / scale
gt_rotation_map = R_align.T @ gt_rotation

# Deduplicated PnP pose.
entry = logs["loc"][QUERY]
cluster = entry["log_clusters"][entry["best_cluster"]]

candidates, keypoint_xy = build_candidates(cluster)
points2D, points3D, support, tied = select_correspondences(
    candidates, keypoint_xy, rec, min_support=1
)

ret = pycolmap.estimate_and_refine_absolute_pose(
    np.asarray(points2D, dtype=float),
    np.asarray(points3D, dtype=float),
    cluster["PnP_ret"]["camera"],
    estimation_options=make_estimation_options(),
)

pose = ret["cam_from_world"]
pnp_R_wc = pose.rotation.matrix().T
pnp_center_map = -pnp_R_wc @ np.asarray(pose.translation)

print(f"Query: {QUERY}")
print(f"PnP centre (map): {np.round(pnp_center_map, 5)}")
print(f"GT centre (map):  {np.round(gt_center_map, 5)}")

print("\nREFERENCE CAMERA GEOMETRY")
print(
    f"{'FRAME':10s} {'DIST PNP':>10s} {'DIST GT':>10s} "
    f"{'ROT PNP':>10s} {'ROT GT':>10s}"
)
print("-" * 60)

for i in np.argsort(np.abs(map_indices - query_index)):
    delta = map_indices[i] - query_index

    if abs(delta) > 200:
        continue

    ref_center = map_centers[i]
    ref_rotation = map_rotations[i]

    dist_pnp = np.linalg.norm(pnp_center_map - ref_center)
    dist_gt = np.linalg.norm(gt_center_map - ref_center)

    rot_pnp = np.degrees(Rotation.from_matrix(
        ref_rotation.T @ pnp_R_wc
    ).magnitude())

    rot_gt = np.degrees(Rotation.from_matrix(
        ref_rotation.T @ gt_rotation_map
    ).magnitude())

    print(
        f"{map_indices[i]:10d} "
        f"{dist_pnp:10.4f} {dist_gt:10.4f} "
        f"{rot_pnp:10.3f} {rot_gt:10.3f}"
    )

print("\nTrajectory position discrepancy in map units:")
print(np.round(pnp_center_map - gt_center_map, 5))
