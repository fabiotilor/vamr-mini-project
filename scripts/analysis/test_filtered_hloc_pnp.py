import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

ROOT = Path("data/01_peanuts_light")
LOG_PATH = ROOT / "hloc/known_pose_test/localization_results.txt_logs.pkl"
MODEL_PATH = ROOT / "reconstruction/calibrated/sparse/1"
OUTPUT = ROOT / "hloc/known_pose_test"

with LOG_PATH.open("rb") as f:
    data = pickle.load(f)

logs = data["loc"]
rec = pycolmap.Reconstruction(str(MODEL_PATH))

original_poses = {}

for image in rec.images.values():
    original_poses[image.name] = image.cam_from_world()

def camera_center_and_rotation(pose):
    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation)
    center = -R_cw.T @ t_cw
    R_wc = R_cw.T
    return center, R_wc

def select_correspondences(cluster, min_support=1):
    point_ids = np.asarray(cluster["points3D_ids"], dtype=np.int64)
    query_indices, support_metadata = cluster["keypoint_index_to_db"]
    query_indices = np.asarray(query_indices, dtype=np.int64)

    # For each query keypoint, count distinct database images
    # supporting each 3D point.
    support = defaultdict(lambda: defaultdict(set))

    for qidx, pid, metadata in zip(
        query_indices, point_ids, support_metadata
    ):
        metadata_pid, db_indices = metadata

        if int(metadata_pid) != int(pid):
            raise RuntimeError("3D point ID mismatch in support metadata.")

        for db_idx in db_indices:
            support[int(qidx)][int(pid)].add(int(db_idx))

    selected = []

    for qidx, candidates in support.items():
        ranked = sorted(
            candidates.items(),
            key=lambda item: (
                -len(item[1]),
                item[0],
            ),
        )

        pid, db_indices = ranked[0]

        if len(db_indices) >= min_support:
            selected.append((qidx, pid, len(db_indices)))

    return selected

def run_pnp(cluster, min_support):
    selected = select_correspondences(cluster, min_support)

    if len(selected) < 4:
        return None, len(selected)

    query_indices = np.array(
        [x[0] for x in selected], dtype=np.int64
    )
    point_ids = np.array(
        [x[1] for x in selected], dtype=np.int64
    )

    # Query keypoints are stored in the log with COLMAP's +0.5 offset.
    keypoints = np.asarray(cluster["keypoints_query"])

    # Recover one keypoint coordinate for each unique query index.
    keypoint_by_index = {}

    for idx, xy in zip(
        cluster["keypoint_index_to_db"][0],
        cluster["keypoints_query"],
    ):
        keypoint_by_index[int(idx)] = np.asarray(xy)

    points2D = np.array(
        [keypoint_by_index[int(i)] for i in query_indices],
        dtype=np.float64,
    )

    points3D = np.array(
        [rec.points3D[int(pid)].xyz for pid in point_ids],
        dtype=np.float64,
    )

    camera = cluster["PnP_ret"]["camera"]

    # Use the same RANSAC configuration as the original HLoc test.
    # The original localizer receives the default HLoc config.
    result = pycolmap.estimate_and_refine_absolute_pose(
        points2D,
        points3D,
        camera,
    )

    return result, len(selected)

def main():
    rows = []

    for qname, query_log in logs.items():
        if qname not in original_poses:
            print("Missing original pose:", qname)
            continue

        cluster = query_log["log_clusters"][query_log["best_cluster"]]

        original_center, original_R = camera_center_and_rotation(
            original_poses[qname]
        )

        original_result = cluster["PnP_ret"]

        if original_result is not None:
            original_center_est, original_R_est = camera_center_and_rotation(
                original_result["cam_from_world"]
            )

            original_position_error = np.linalg.norm(
                original_center_est - original_center
            )

            original_rotation_error = np.degrees(
                Rotation.from_matrix(
                    original_R.T @ original_R_est
                ).magnitude()
            )
        else:
            original_position_error = np.nan
            original_rotation_error = np.nan

        for min_support in [1, 2]:
            result, n_corr = run_pnp(cluster, min_support)

            if result is None:
                position_error = np.nan
                rotation_error = np.nan
                n_inliers = 0
            else:
                estimated_center, estimated_R = camera_center_and_rotation(
                    result["cam_from_world"]
                )

                position_error = np.linalg.norm(
                    estimated_center - original_center
                )

                rotation_error = np.degrees(
                    Rotation.from_matrix(
                        original_R.T @ estimated_R
                    ).magnitude()
                )

                n_inliers = result["num_inliers"]

            rows.append({
                "image": qname,
                "min_support": min_support,
                "correspondences": n_corr,
                "inliers": n_inliers,
                "position_error_m": position_error,
                "rotation_error_deg": rotation_error,
            })

            print(
                f"{qname:<30} "
                f"support>={min_support} "
                f"corr={n_corr:4d} "
                f"inliers={n_inliers:4d} "
                f"position={position_error:9.4f} m "
                f"rotation={rotation_error:8.3f} deg"
            )

        print(
            f"  Original HLoc: "
            f"position={original_position_error:.4f} m, "
            f"rotation={original_rotation_error:.3f} deg"
        )

    csv_path = OUTPUT / "filtered_pnp_results.csv"

    import csv

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", csv_path)

    print("\nSUMMARY")

    for support in [1, 2]:
        subset = [
            r for r in rows
            if r["min_support"] == support
            and np.isfinite(r["position_error_m"])
        ]

        p = np.array([r["position_error_m"] for r in subset])
        rot = np.array([r["rotation_error_deg"] for r in subset])

        print(f"\nMinimum support {support}")
        print("Localized:", len(subset), "/ 30")
        print(f"Median position error: {np.median(p):.4f} m")
        print(f"Median rotation error: {np.median(rot):.3f} deg")
        print(f"P90 position error: {np.percentile(p, 90):.4f} m")
        print(f"P90 rotation error: {np.percentile(rot, 90):.3f} deg")

if __name__ == "__main__":
    main()
