import pickle
from collections import defaultdict

import numpy as np
import pycolmap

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

with LOGS_PATH.open("rb") as f:
    logs = pickle.load(f)

rec = pycolmap.Reconstruction(str(MAP))

rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]

from scipy.spatial.transform import Rotation
gt_rotations = Rotation.from_quat(gt[:, 4:8])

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

entry = logs["loc"][QUERY]
cluster = entry["log_clusters"][entry["best_cluster"]]

candidates, keypoint_xy = build_candidates(cluster)

points2D, points3D, support, tied = select_correspondences(
    candidates, keypoint_xy, rec, min_support=1
)

points2D = np.asarray(points2D, dtype=float)
points3D = np.asarray(points3D, dtype=float)

ret = pycolmap.estimate_and_refine_absolute_pose(
    points2D,
    points3D,
    cluster["PnP_ret"]["camera"],
    estimation_options=make_estimation_options(),
)

mask = np.asarray(ret["inlier_mask"], dtype=bool)

pose = ret["cam_from_world"]
R_cw = pose.rotation.matrix()
t_cw = np.asarray(pose.translation)

points_camera = (R_cw @ points3D.T).T + t_cw
projected = cluster["PnP_ret"]["camera"].img_from_cam(
    np.ascontiguousarray(points_camera, dtype=np.float64)
)

errors = np.linalg.norm(points2D - projected, axis=1)

# Reconstruct which reference images support each selected 3D point.
point_to_db = cluster["keypoint_index_to_db"][1]
db_ids = cluster["db"]

support_by_point = []

for point_id, db_positions in point_to_db:
    support_by_point.append(set(int(p) for p in db_positions))

groups = defaultdict(lambda: {
    "errors": [],
    "points": set(),
    "support": [],
})

for i in np.where(mask)[0]:
    point_id = int(ret["inlier_mask"].shape[0] and 0)  # placeholder
    # Correspondence order follows the selected query keypoints.
    # Recover point ID from the selected 3D coordinate.
    distances = np.linalg.norm(
        np.asarray([
            rec.points3D[pid].xyz
            for pid in rec.points3D
        ]) - points3D[i],
        axis=1,
    )
    point_id = list(rec.points3D.keys())[int(np.argmin(distances))]

    for db_position in support_by_point[i]:
        image_id = db_ids[db_position]
        image_name = rec.images[image_id].name

        groups[image_name]["errors"].append(errors[i])
        groups[image_name]["points"].add(point_id)
        groups[image_name]["support"].append(len(support_by_point[i]))

print("\nINLIER SUPPORT BY REFERENCE IMAGE")
print(
    f"{'REFERENCE':30s} {'INL':>5s} "
    f"{'3D PTS':>7s} {'MED ERR':>9s} {'SUPPORT':>9s}"
)
print("-" * 75)

for name, data in sorted(
    groups.items(),
    key=lambda item: len(item[1]["errors"]),
    reverse=True,
):
    print(
        f"{name:30s} "
        f"{len(data['errors']):5d} "
        f"{len(data['points']):7d} "
        f"{np.median(data['errors']):9.2f} "
        f"{np.median(data['support']):9.1f}"
    )

print("\nTotal PnP inliers:", int(mask.sum()))
print("Unique 3D inlier points:", len(set(
    tuple(np.round(p, 6)) for p in points3D[mask]
)))
