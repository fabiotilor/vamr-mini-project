import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import pycolmap

ROOT = Path("data/01_peanuts_light")
LOG_PATH = ROOT / "hloc/known_pose_test/localization_results.txt_logs.pkl"
MODEL_PATH = ROOT / "reconstruction/calibrated/sparse/1"

IMAGE_NAME = "frame_0000000540.png"

with LOG_PATH.open("rb") as f:
    data = pickle.load(f)

rec = pycolmap.Reconstruction(str(MODEL_PATH))

image = next(
    im for im in rec.images.values()
    if im.name == IMAGE_NAME
)

camera = rec.cameras[image.camera_id]
pose = image.cam_from_world()

# Original COLMAP observations.
original = {}

for idx, p2d in enumerate(image.points2D):
    if p2d.has_point3D():
        original[idx] = (
            p2d.xy,
            int(p2d.point3D_id),
        )

# HLoc correspondence log.
cluster = data["loc"][IMAGE_NAME]["log_clusters"][
    data["loc"][IMAGE_NAME]["best_cluster"]
]

q_indices = np.asarray(
    cluster["keypoint_index_to_db"][0],
    dtype=int,
)

point_ids = np.asarray(
    cluster["points3D_ids"],
    dtype=int,
)

keypoints = np.asarray(cluster["keypoints_query"])
inliers = np.asarray(
    cluster["PnP_ret"]["inlier_mask"],
    dtype=bool,
)

# Query keypoint coordinates, indexed by query feature index.
keypoint_by_index = {}

for idx, xy in zip(q_indices, keypoints):
    keypoint_by_index[int(idx)] = np.asarray(xy)

# Reproject 3D points using the ORIGINAL known camera pose.
def project(point_id):
    xyz = rec.points3D[int(point_id)].xyz
    xyz_camera = pose * xyz
    return camera.img_from_cam(xyz_camera)

errors = []
inlier_errors = []
matching_original_ids = []
missing_original = 0

for qidx, pid, is_inlier in zip(q_indices, point_ids, inliers):
    xy = keypoint_by_index[int(qidx)]

    projected = project(pid)

    if projected is None:
        continue

    error = np.linalg.norm(np.asarray(projected) - xy)
    errors.append(error)

    if is_inlier:
        inlier_errors.append(error)

    # Does this query keypoint have an original COLMAP 3D observation?
    if int(qidx) in original:
        original_xy, original_pid = original[int(qidx)]

        if original_pid == int(pid):
            matching_original_ids.append((qidx, pid))

print("Image:", IMAGE_NAME)
print("Original COLMAP 2D-3D observations:", len(original))
print("HLoc correspondences:", len(q_indices))
print("HLoc PnP inliers:", int(inliers.sum()))
print("HLoc query keypoints with original observations:",
      sum(int(i) in original for i in q_indices))
print("Exact matching original 3D point IDs:", len(matching_original_ids))

def report(values, name):
    values = np.asarray(values, dtype=float)

    print("\n" + name)

    if len(values) == 0:
        print("No valid projections")
        return

    print("Count:", len(values))
    print(f"Median: {np.median(values):.3f} px")
    print(f"P90:    {np.percentile(values, 90):.3f} px")
    print(f"Mean:   {np.mean(values):.3f} px")

report(errors, "ALL HLOC CORRESPONDENCES, ORIGINAL POSE")
report(inlier_errors, "HLOC PNP INLIERS, ORIGINAL POSE")

