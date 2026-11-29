import pickle
import numpy as np
import pycolmap

from pathlib import Path
from scipy.spatial.transform import Rotation

ROOT = Path("data/01_peanuts_light")
OUTPUT = ROOT / "event_feature_test/localization_common"

rec = pycolmap.Reconstruction(
    str(ROOT / "reconstruction_superpoint_common")
)

with open(OUTPUT / "event_localization_results.txt_logs.pkl", "rb") as f:
    logs = pickle.load(f)


def pose_center(pose):
    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation)
    return -R_cw.T @ t_cw, R_cw.T


for name, entry in logs["loc"].items():
    cluster = entry["log_clusters"][entry["best_cluster"]]

    kp = np.asarray(cluster["keypoints_query"], dtype=np.float64)
    ids = np.asarray(cluster["points3D_ids"], dtype=np.uint64)

    xyz = np.asarray([
        rec.points3D[int(pid)].xyz for pid in ids
    ], dtype=np.float64)

    original = cluster["PnP_ret"]
    camera = original["camera"]
    original_pose = original["cam_from_world"]

    C_original, R_original = pose_center(original_pose)

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    print(
        f"{'Threshold':>10} {'Inliers':>10} "
        f"{'Unique 3D':>12} {'Grid':>8} "
        f"{'Pose shift':>14} {'Rot shift':>12}"
    )

    for threshold in [2.0, 4.0, 6.0, 8.0, 12.0]:
        result = pycolmap.estimate_and_refine_absolute_pose(
            kp,
            xyz,
            camera,
            estimation_options={
                "ransac": {
                    "max_error": threshold,
                }
            },
        )

        if result is None:
            print(f"{threshold:10.1f} {'FAILED':>10}")
            continue

        mask = np.asarray(result["inlier_mask"], dtype=bool)
        pose = result["cam_from_world"]
        C, R = pose_center(pose)

        unique_3d = len(np.unique(ids[mask]))

        inlier_kp = kp[mask]
        gx = np.clip((inlier_kp[:, 0] / 640 * 4).astype(int), 0, 3)
        gy = np.clip((inlier_kp[:, 1] / 480 * 4).astype(int), 0, 3)
        grid = len(set(zip(gx, gy)))

        position_shift = np.linalg.norm(C - C_original) * 1000
        rotation_shift = np.degrees(
            Rotation.from_matrix(R_original.T @ R).magnitude()
        )

        print(
            f"{threshold:10.1f} "
            f"{mask.sum():10d} "
            f"{unique_3d:12d} "
            f"{grid:8d} "
            f"{position_shift:11.1f} mm "
            f"{rotation_shift:10.3f}°"
        )

