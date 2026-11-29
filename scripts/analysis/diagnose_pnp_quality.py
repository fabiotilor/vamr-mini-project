import pickle
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


ROOT = Path("data/01_peanuts_light")
LOG_PATH = ROOT / "hloc/localization_results.txt_logs.pkl"
RECON_PATH = ROOT / "reconstruction/calibrated/sparse/1"

WIDTH = 640
HEIGHT = 480

print("Loading COLMAP reconstruction...")
reconstruction = pycolmap.Reconstruction(str(RECON_PATH))
map_points = reconstruction.points3D

print("Map points:", len(map_points))

with LOG_PATH.open("rb") as f:
    logs = pickle.load(f)

print("\n" + "=" * 110)
print("PNP INLIER QUALITY DIAGNOSTICS")
print("=" * 110)

for name, entry in logs["loc"].items():
    best = entry.get("best_cluster")
    clusters = entry.get("log_clusters", [])

    if best is None or best >= len(clusters):
        continue

    cluster = clusters[best]
    ret = cluster.get("PnP_ret")

    if ret is None:
        print(f"\n{name}: PnP failed")
        continue

    mask = np.asarray(ret["inlier_mask"], dtype=bool)
    keypoints = np.asarray(
        cluster["keypoints_query"], dtype=np.float64
    )
    point_ids = [int(pid) for pid in cluster["points3D_ids"]]

    if not (
        len(mask) == len(keypoints) == len(point_ids)
    ):
        print(f"\n{name}: ARRAY LENGTH MISMATCH")
        print("Mask:", len(mask))
        print("Keypoints:", len(keypoints))
        print("Point IDs:", len(point_ids))
        continue

    # Recover 3D coordinates from the reference reconstruction.
    xyz = np.full((len(point_ids), 3), np.nan)

    missing_ids = []

    for i, pid in enumerate(point_ids):
        if pid in map_points:
            xyz[i] = np.asarray(map_points[pid].xyz)
        else:
            missing_ids.append(pid)

    valid = np.all(np.isfinite(xyz), axis=1)
    valid_inliers = mask & valid

    inlier_kp = keypoints[valid_inliers]
    inlier_3d = xyz[valid_inliers]

    n_matches = len(mask)
    n_inliers = int(mask.sum())
    n_valid_inliers = int(valid_inliers.sum())

    print(f"\n{name}")
    print("-" * 75)
    print(f"Matches:              {n_matches}")
    print(f"PnP inliers:          {n_inliers}")
    print(f"Valid 3D inliers:     {n_valid_inliers}")
    print(f"Inlier ratio:         {n_inliers / max(n_matches, 1):.2%}")
    print(f"Missing map IDs:      {len(missing_ids)}")

    counts = Counter(point_ids)
    duplicate_count = sum(1 for count in counts.values() if count > 1)

    print(f"Unique 3D points:     {len(counts)}")
    print(f"Repeated 3D IDs:      {duplicate_count}")

    if n_valid_inliers < 4:
        print("Too few valid inliers for further diagnostics.")
        continue

    # 2D image coverage.
    x_min, y_min = inlier_kp.min(axis=0)
    x_max, y_max = inlier_kp.max(axis=0)

    bbox_area = (x_max - x_min) * (y_max - y_min)
    bbox_ratio = bbox_area / (WIDTH * HEIGHT)

    grid_x = np.clip(
        (inlier_kp[:, 0] / WIDTH * 4).astype(int), 0, 3
    )
    grid_y = np.clip(
        (inlier_kp[:, 1] / HEIGHT * 3).astype(int), 0, 2
    )

    occupied_cells = len(set(zip(grid_x, grid_y)))

    hull = cv2.convexHull(
        inlier_kp.astype(np.float32).reshape(-1, 1, 2)
    )
    hull_area = cv2.contourArea(hull)
    hull_ratio = hull_area / (WIDTH * HEIGHT)

    print(f"Image bbox coverage:  {bbox_ratio:.2%}")
    print(f"Image hull coverage:  {hull_ratio:.2%}")
    print(f"Occupied grid cells:  {occupied_cells}/12")

    # 3D spatial coverage.
    centered = inlier_3d - inlier_3d.mean(axis=0)

    singular_values = np.linalg.svd(
        centered, compute_uv=False
    )

    print(
        "3D singular values:   ",
        np.round(singular_values, 4)
    )

    # Reprojection error using the PnP pose.
    camera = ret["camera"]
    params = np.asarray(camera.params, dtype=np.float64)

    fx, fy, cx, cy, k1, k2, p1, p2 = params

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ], dtype=np.float64)

    dist = np.array(
        [k1, k2, p1, p2],
        dtype=np.float64
    )

    pose = ret["cam_from_world"]

    quat_xyzw = np.asarray(pose.rotation.quat)
    translation = np.asarray(
        pose.translation, dtype=np.float64
    )

    rvec = Rotation.from_quat(quat_xyzw).as_rotvec()

    projected, _ = cv2.projectPoints(
        inlier_3d.astype(np.float64),
        rvec,
        translation,
        K,
        dist,
    )

    projected = projected.reshape(-1, 2)

    errors = np.linalg.norm(
        projected - inlier_kp,
        axis=1
    )

    print(f"Reprojection median:  {np.median(errors):.3f} px")
    print(f"Reprojection P90:     {np.percentile(errors, 90):.3f} px")
    print(f"Reprojection max:     {np.max(errors):.3f} px")

print("\n" + "=" * 110)
print("END")
print("=" * 110)
