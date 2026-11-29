from pathlib import Path
import pickle
import re
import sys

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path.cwd() / "hloc"))

ROOT = Path("data/01_peanuts_light")
MODEL = ROOT / "reconstruction/calibrated/sparse/1"
MODEL_TXT = ROOT / "reconstruction/calibrated/txt/images.txt"

LOG_PATH = ROOT / "hloc/localization_results.txt_logs.pkl"
POSE_PATH = ROOT / "hloc/localization_results.txt"

RGB_TIMESTAMPS = ROOT / "images_timestamps.txt"
GROUND_TRUTH = ROOT / "stamped_groundtruth.txt"

QUERIES = [
    "frame_0000000587.png",
    "frame_0000000707.png",
    "frame_0000000882.png",
]

# Kalibr transform from RGB cam0 to event cam1.
R_10 = np.array([
    [0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [0.001703024953250547,  0.9997299470300008, -0.023176123864880376],
    [0.014289955220253567,  0.02314946137886844,  0.9996298813149167],
])

t_10 = np.array([
    -0.00011238613157578769,
    -0.0005981481496958399,
    -0.004416681577516066,
])

R_01 = R_10.T
t_01 = -R_10.T @ t_10


def frame_index(name):
    return int(re.search(r"frame_(\d+)\.png", name).group(1))


def load_colmap_text_poses(path):
    names = []
    centers = []
    rotations_wc = []

    for line in path.read_text().splitlines():
        fields = line.split()

        if len(fields) < 10:
            continue

        try:
            int(fields[0])
            int(fields[8])
        except ValueError:
            continue

        qw, qx, qy, qz = map(float, fields[1:5])
        t = np.array(list(map(float, fields[5:8])))

        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        R_wc = R_cw.T
        center = -R_wc @ t

        names.append(fields[9])
        centers.append(center)
        rotations_wc.append(R_wc)

    return names, np.asarray(centers), np.asarray(rotations_wc)


def load_localized_poses(path):
    poses = {}

    for line in path.read_text().splitlines():
        fields = line.split()

        if len(fields) != 8:
            continue

        name = fields[0]
        qw, qx, qy, qz = map(float, fields[1:5])
        t = np.array(list(map(float, fields[5:8])))

        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        R_wc = R_cw.T
        center = -R_wc @ t

        poses[name] = (center, R_wc)

    return poses


def umeyama_alignment(source, target):
    """Find target ~= scale * R @ source + translation."""

    mu_s = source.mean(axis=0)
    mu_t = target.mean(axis=0)

    src = source - mu_s
    tgt = target - mu_t

    covariance = src.T @ tgt / len(source)
    U, singular_values, Vt = np.linalg.svd(covariance)

    correction = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        correction[-1, -1] = -1

    R = Vt.T @ correction @ U.T
    variance = np.mean(np.sum(src ** 2, axis=1))

    scale = np.sum(singular_values * np.diag(correction)) / variance
    translation = mu_t - scale * R @ mu_s

    return scale, R, translation


def load_ground_truth():
    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    return rgb_ts, gt_ts, gt_positions, gt_rotations


def interpolate_gt(name, rgb_ts, gt_ts, gt_positions, gt_rotations):
    idx = frame_index(name)
    timestamp = rgb_ts[idx]

    position = np.array([
        np.interp(timestamp, gt_ts, gt_positions[:, axis])
        for axis in range(3)
    ])

    rotation = Slerp(gt_ts, gt_rotations)([timestamp]).as_matrix()[0]

    return position, rotation


def project_points(points3D, center, R_wc, camera):
    R_cw = R_wc.T
    t_cw = -R_cw @ center

    params = np.asarray(camera.params, dtype=float)

    # COLMAP OPENCV parameter order:
    # fx, fy, cx, cy, k1, k2, p1, p2
    if camera.model_name != "OPENCV":
        raise RuntimeError(
            f"Expected OPENCV query camera, got {camera.model_name}"
        )

    K = np.array([
        [params[0], 0, params[2]],
        [0, params[1], params[3]],
        [0, 0, 1],
    ])

    distortion = params[4:8]

    projected, _ = cv2.projectPoints(
        np.asarray(points3D, dtype=np.float64).reshape(-1, 1, 3),
        cv2.Rodrigues(R_cw)[0],
        t_cw,
        K,
        distortion,
    )

    camera_points = (
        R_cw @ np.asarray(points3D).T + t_cw[:, None]
    ).T

    return projected.reshape(-1, 2), camera_points[:, 2]


def report_reprojection(label, points3D, observed, center, R_wc, camera):
    projected, depths = project_points(points3D, center, R_wc, camera)

    errors = np.linalg.norm(projected - observed, axis=1)
    positive = depths > 0

    print(f"\n{label}")
    print(f"  Points evaluated: {len(errors)}")
    print(f"  Positive depth:   {positive.sum()}/{len(depths)}")
    print(f"  Median reproj.:   {np.median(errors):.3f} px")
    print(f"  P90 reproj.:      {np.percentile(errors, 90):.3f} px")
    print(f"  P95 reproj.:      {np.percentile(errors, 95):.3f} px")
    print(f"  Mean reproj.:     {np.mean(errors):.3f} px")
    print(f"  Maximum:          {np.max(errors):.3f} px")

    if np.any(positive):
        print(
            "  Median positive-depth error:",
            f"{np.median(errors[positive]):.3f} px"
        )

    return errors, depths


def main():
    reconstruction = pycolmap.Reconstruction(MODEL)

    # Map camera poses are RGB cam0 poses.
    map_names, map_centers, map_rotations_wc = load_colmap_text_poses(
        MODEL_TXT
    )

    rgb_ts, gt_ts, gt_positions, gt_rotations = load_ground_truth()

    # Fit the same cam1-based Sim(3) as the existing evaluator.
    map_centers_cam1 = map_centers + np.einsum(
        "nij,j->ni", map_rotations_wc, t_01
    )

    map_rotations_cam1_wc = np.einsum(
        "nij,jk->nik", map_rotations_wc, R_01
    )

    map_indices = np.array([frame_index(n) for n in map_names])
    map_timestamps = rgb_ts[map_indices]

    map_gt_positions = np.column_stack([
        np.interp(map_timestamps, gt_ts, gt_positions[:, axis])
        for axis in range(3)
    ])

    scale, R_align, translation = umeyama_alignment(
        map_centers_cam1, map_gt_positions
    )

    print("=" * 78)
    print("MAP-ONLY SIM(3) ALIGNMENT")
    print("=" * 78)
    print("Map poses:", len(map_centers))
    print(f"Scale: {scale:.8f}")
    print("Rotation determinant:", np.linalg.det(R_align))

    # Load localized query poses and logs.
    localized_poses = load_localized_poses(POSE_PATH)

    with LOG_PATH.open("rb") as f:
        logs = pickle.load(f)

    # Load the actual sparse 3D map points.
    map_points = reconstruction.points3D

    for name in QUERIES:
        print("\n" + "=" * 78)
        print("QUERY:", name)
        print("=" * 78)

        entry = logs["loc"][name]
        cluster = entry["log_clusters"][entry["best_cluster"]]
        pnp = cluster["PnP_ret"]

        mask = np.asarray(pnp["inlier_mask"], dtype=bool)

        all_point_ids = np.asarray(cluster["points3D_ids"])
        all_keypoints = np.asarray(cluster["keypoints_query"])

        point_ids = all_point_ids[mask]
        observed = all_keypoints[mask].astype(np.float64)

        points3D = np.asarray([
            map_points[int(point_id)].xyz
            for point_id in point_ids
        ], dtype=np.float64)

        print("PnP inliers:", len(points3D))
        print("Unique 3D points:", len(np.unique(point_ids)))

        camera = pnp["camera"]

        print("Query camera:", camera.model_name)
        print("Query camera parameters:", camera.params)

        # HLoc estimated pose, expressed in COLMAP map coordinates.
        estimated_center, estimated_R_wc = localized_poses[name]

        # Interpolate GT cam1 pose at this RGB frame timestamp.
        gt_center_cam1, gt_R_wc_cam1 = interpolate_gt(
            name, rgb_ts, gt_ts, gt_positions, gt_rotations
        )

        # Convert GT cam1 pose to RGB cam0.
        gt_R_wc_cam0 = gt_R_wc_cam1 @ R_10
        gt_center_cam0 = gt_center_cam1 + gt_R_wc_cam1 @ t_10
        # Invert the map-to-GT Sim(3) to express GT cam0 in map coordinates.
        gt_center_map = (
            R_align.T @ (gt_center_cam0 - translation)
        ) / scale

        gt_R_wc_map = R_align.T @ gt_R_wc_cam0

        # Compare the two poses against exactly the same inlier points.
        report_reprojection(
            "HLoc estimated pose",
            points3D,
            observed,
            estimated_center,
            estimated_R_wc,
            camera,
        )

        report_reprojection(
            "Ground-truth RGB cam0 pose, transformed to map frame",
            points3D,
            observed,
            gt_center_map,
            gt_R_wc_map,
            camera,
        )

        print("\nPose comparison in map coordinates:")
        print(
            "  Center distance:",
            f"{np.linalg.norm(estimated_center - gt_center_map):.6f}"
        )

        relative_rotation = gt_R_wc_map.T @ estimated_R_wc
        angle = np.degrees(
            Rotation.from_matrix(relative_rotation).magnitude()
        )
        print(f"  Rotation difference: {angle:.3f} degrees")


if __name__ == "__main__":
    main()
