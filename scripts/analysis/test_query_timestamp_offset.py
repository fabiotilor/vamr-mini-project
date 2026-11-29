import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_deduplicated_pnp import (
    MAP, LOGS_PATH, RGB_TIMESTAMPS, GROUND_TRUTH,
    frame_index, interpolate_gt, umeyama_alignment,
)

import pickle
import pycolmap

QUERY = "frame_0000001527.png"

with LOGS_PATH.open("rb") as f:
    logs = pickle.load(f)

rec = pycolmap.Reconstruction(str(MAP))

rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

# Fixed map-to-GT alignment.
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

map_gt_positions, _ = interpolate_gt(
    map_indices, rgb_ts, gt_ts, gt_positions, gt_rotations
)

scale, R_align, translation = umeyama_alignment(
    map_centers, map_gt_positions
)

# Obtain the deduplicated PnP pose.
from evaluate_deduplicated_pnp import (
    build_candidates, select_correspondences, make_estimation_options
)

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

C_pnp_gt = scale * (R_align @ C_pnp_map) + translation
R_pnp_gt = R_align @ R_pnp_wc

query_index = frame_index(QUERY)
query_time = rgb_ts[query_index]

print(f"Query: {QUERY}")
print(f"RGB timestamp: {query_time:.6f}")
print(f"PnP inliers: {ret['num_inliers']}/{len(points2D)}")
print()
print(f"{'OFFSET MS':>10} {'POS MM':>12} {'ROT DEG':>12}")
print("-" * 38)

results = []

for offset_ms in np.arange(-100, 101, 2):
    shifted_time = query_time + offset_ms / 1000.0

    if shifted_time < gt_ts[0] or shifted_time > gt_ts[-1]:
        continue

    gt_position = np.array([
        np.interp(shifted_time, gt_ts, gt_positions[:, j])
        for j in range(3)
    ])

    # Interpolate quaternion using scipy Slerp.
    from scipy.spatial.transform import Slerp

    gt_rotation = Slerp(
        gt_ts, gt_rotations
    )([shifted_time])[0].as_matrix()

    position_error = np.linalg.norm(C_pnp_gt - gt_position)
    rotation_error = np.degrees(
        Rotation.from_matrix(R_pnp_gt.T @ gt_rotation).magnitude()
    )

    results.append((
        offset_ms,
        position_error * 1000,
        rotation_error
    ))

for offset, pos, rot in results:
    if offset % 10 == 0:
        print(f"{offset:10.1f} {pos:12.2f} {rot:12.3f}")

best = min(results, key=lambda x: x[1] + 20 * x[2])

print("\nBest combined offset (position mm + 20 * rotation degrees):")
print(
    f"Offset: {best[0]:.1f} ms, "
    f"position: {best[1]:.2f} mm, "
    f"rotation: {best[2]:.3f} deg"
)

print("\nIndependent minima:")
print("Best position:", min(results, key=lambda x: x[1]))
print("Best rotation:", min(results, key=lambda x: x[2]))
