import pickle
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from evaluate_deduplicated_pnp import (
    ROOT, MAP, LOGS_PATH, RGB_TIMESTAMPS, GROUND_TRUTH,
    frame_index, interpolate_gt, umeyama_alignment,
    build_candidates, select_correspondences, make_estimation_options,
)

QUERY = "frame_0000001527.png"
QUERY_INDEX = frame_index(QUERY)

with LOGS_PATH.open("rb") as f:
    logs = pickle.load(f)

rec = pycolmap.Reconstruction(str(MAP))

rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

# Extract map camera centres and camera-to-world rotations.
names, indices, centers, rotations = [], [], [], []

for image in rec.images.values():
    pose = image.cam_from_world()
    R_wc = pose.rotation.matrix().T
    t_cw = np.asarray(pose.translation)
    center = -R_wc @ t_cw

    names.append(image.name)
    indices.append(frame_index(image.name))
    centers.append(center)
    rotations.append(R_wc)

indices = np.asarray(indices)
centers = np.asarray(centers)
rotations = np.asarray(rotations)

map_gt_positions, map_gt_rotations = interpolate_gt(
    indices, rgb_ts, gt_ts, gt_positions, gt_rotations
)

# Global alignment.
global_scale, global_R, global_t = umeyama_alignment(
    centers, map_gt_positions
)

def evaluate_alignment(label, scale, R, t, selected):
    aligned_centers = scale * (R @ centers[selected].T).T + t
    pos_errors = np.linalg.norm(
        aligned_centers - map_gt_positions[selected], axis=1
    ) * 1000

    aligned_rotations = np.einsum(
        "ij,njk->nik", R, rotations[selected]
    )

    rot_errors = np.degrees(Rotation.from_matrix(
        np.einsum(
            "nji,njk->nik",
            map_gt_rotations[selected],
            aligned_rotations,
        )
    ).magnitude())

    print(f"\n{label}")
    print(f"  Number of map frames: {len(selected)}")
    print(
        f"  Position residual mm: "
        f"median={np.median(pos_errors):.2f}, "
        f"P90={np.percentile(pos_errors, 90):.2f}, "
        f"max={np.max(pos_errors):.2f}"
    )
    print(
        f"  Rotation residual deg: "
        f"median={np.median(rot_errors):.3f}, "
        f"P90={np.percentile(rot_errors, 90):.3f}, "
        f"max={np.max(rot_errors):.3f}"
    )

    return pos_errors, rot_errors


all_indices = np.arange(len(indices))
global_pos_errors, global_rot_errors = evaluate_alignment(
    "GLOBAL ALIGNMENT, ALL MAP FRAMES",
    global_scale, global_R, global_t, all_indices
)

distances = np.abs(indices - QUERY_INDEX)
nearest_order = np.argsort(distances)

print("\nNEAREST MAP FRAMES, GLOBAL ALIGNMENT")
print(
    f"{'FRAME':10s} {'DELTA':>7s} "
    f"{'POS MM':>10s} {'ROT DEG':>10s}"
)
for i in nearest_order[:15]:
    print(
        f"{indices[i]:10d} {indices[i] - QUERY_INDEX:7d} "
        f"{global_pos_errors[i]:10.2f} {global_rot_errors[i]:10.3f}"
    )

# Fit local Sim(3) alignments using progressively larger neighbourhoods.
local_alignments = {}

for count in [10, 20, 40, 80]:
    selected = nearest_order[:count]
    alignment = umeyama_alignment(
        centers[selected], map_gt_positions[selected]
    )
    scale, R, t = alignment
    local_alignments[count] = alignment

    evaluate_alignment(
        f"LOCAL ALIGNMENT, {count} NEAREST MAP FRAMES",
        scale, R, t, selected
    )

# Re-estimate the query pose using the same deduplicated correspondences.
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
R_pnp_wc = pose.rotation.matrix().T
C_pnp_map = -R_pnp_wc @ np.asarray(pose.translation)

query_gt_position, query_gt_rotation = interpolate_gt(
    np.array([QUERY_INDEX]), rgb_ts, gt_ts,
    gt_positions, gt_rotations
)
query_gt_position = query_gt_position[0]
query_gt_rotation = query_gt_rotation[0]

print("\nQUERY POSE COMPARISON UNDER DIFFERENT ALIGNMENTS")

for label, alignment in [
    ("GLOBAL", (global_scale, global_R, global_t)),
    *[
        (f"LOCAL-{count}", alignment)
        for count, alignment in local_alignments.items()
    ],
]:
    scale, R, t = alignment

    pnp_center_gt = scale * (R @ C_pnp_map) + t
    pnp_rotation_gt = R @ R_pnp_wc

    pos_error = np.linalg.norm(
        pnp_center_gt - query_gt_position
    ) * 1000

    rot_error = np.degrees(Rotation.from_matrix(
        query_gt_rotation.T @ pnp_rotation_gt
    ).magnitude())

    print(
        f"{label:10s} position={pos_error:8.2f} mm  "
        f"rotation={rot_error:7.3f} deg  "
        f"scale={scale:.9f}"
    )

print("\nQuery GT position:", np.round(query_gt_position, 6))
print("PnP map centre:   ", np.round(C_pnp_map, 6))
