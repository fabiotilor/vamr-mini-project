import pickle
import numpy as np
import pycolmap

from scipy.spatial.transform import Rotation, Slerp

from evaluate_deduplicated_pnp import (
    MAP, LOGS_PATH, RGB_TIMESTAMPS, GROUND_TRUTH,
    frame_index, interpolate_gt, umeyama_alignment,
    build_candidates, select_correspondences,
    make_estimation_options,
)


TARGETS = [
    "frame_0000001527.png",
    "frame_0000001587.png",
]

OFFSETS_MS = [-30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30]


def project(camera, R_cw, t_cw, points3D):
    camera_points = (R_cw @ points3D.T).T + t_cw
    valid = camera_points[:, 2] > 1e-8

    projected = np.full((len(points3D), 2), np.nan)

    if np.any(valid):
        projected[valid] = camera.img_from_cam(
            np.ascontiguousarray(
                camera_points[valid], dtype=np.float64
            )
        )

    return projected, valid


def main():
    with LOGS_PATH.open("rb") as f:
        logs = pickle.load(f)

    reconstruction = pycolmap.Reconstruction(str(MAP))

    rgb_ts = np.loadtxt(
        RGB_TIMESTAMPS, dtype=np.int64
    ) / 1e6

    gt = np.loadtxt(GROUND_TRUTH, comments="#")
    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    # Reproduce map-to-GT alignment.
    map_centers = []
    map_indices = []

    for image in reconstruction.images.values():
        pose = image.cam_from_world()
        R_wc = pose.rotation.matrix().T
        center = -R_wc @ np.asarray(pose.translation)

        map_centers.append(center)
        map_indices.append(frame_index(image.name))

    map_centers = np.asarray(map_centers)
    map_indices = np.asarray(map_indices)

    map_gt_positions, _ = interpolate_gt(
        map_indices, rgb_ts, gt_ts,
        gt_positions, gt_rotations
    )

    scale, R_align, translation = umeyama_alignment(
        map_centers, map_gt_positions
    )

    print(f"Sim3 scale: {scale:.9f}")

    options = make_estimation_options()

    for name in TARGETS:
        print("\n" + "=" * 90)
        print(name)
        print("=" * 90)

        entry = logs["loc"][name]
        cluster = entry["log_clusters"][entry["best_cluster"]]

        candidates, keypoint_xy = build_candidates(cluster)

        points2D, points3D, support, tied = select_correspondences(
            candidates, keypoint_xy, reconstruction, min_support=1
        )

        points2D = np.asarray(points2D, dtype=float)
        points3D = np.asarray(points3D, dtype=float)

        camera = cluster["PnP_ret"]["camera"]

        ret = pycolmap.estimate_and_refine_absolute_pose(
            points2D, points3D, camera,
            estimation_options=options,
        )

        if ret is None:
            print("PnP failed.")
            continue

        pnp_pose = ret["cam_from_world"]
        pnp_R_cw = pnp_pose.rotation.matrix()
        pnp_t_cw = np.asarray(pnp_pose.translation)
        inliers = np.asarray(ret["inlier_mask"], dtype=bool)

        pnp_projected, pnp_valid = project(
            camera, pnp_R_cw, pnp_t_cw, points3D
        )

        pnp_errors = np.linalg.norm(
            points2D - pnp_projected, axis=1
        )

        pnp_center_map = (
            -pnp_R_cw.T @ pnp_t_cw
        )

        pnp_center_gt = (
            scale * R_align @ pnp_center_map + translation
        )

        pnp_R_wc_gt = R_align @ pnp_R_cw.T

        index = frame_index(name)
        timestamp = rgb_ts[index]

        print(f"RGB timestamp: {timestamp:.9f} s")
        print(f"PnP inliers: {inliers.sum()}/{len(points2D)}")
        print(
            f"PnP median reprojection error on inliers: "
            f"{np.median(pnp_errors[inliers]):.3f} px"
        )

        print()
        print(
            f"{'OFFSET':>9s} "
            f"{'POS ERR':>12s} "
            f"{'ROT ERR':>10s} "
            f"{'GT REPROJ':>12s} "
            f"{'GT REPROJ P90':>14s}"
        )
        print("-" * 65)

        for offset_ms in OFFSETS_MS:
            query_timestamp = timestamp + offset_ms / 1000.0

            gt_position = np.array([
                np.interp(
                    query_timestamp, gt_ts, gt_positions[:, axis]
                )
                for axis in range(3)
            ])

            gt_rotation = Slerp(
                gt_ts, gt_rotations
            )([query_timestamp]).as_matrix()[0]

            # Transform offset GT pose into map coordinates.
            gt_center_map = (
                R_align.T @ (gt_position - translation)
            ) / scale

            gt_R_wc_map = R_align.T @ gt_rotation
            gt_R_cw_map = gt_R_wc_map.T
            gt_t_cw_map = -gt_R_cw_map @ gt_center_map

            gt_projected, gt_valid = project(
                camera, gt_R_cw_map,
                gt_t_cw_map, points3D
            )

            valid_inliers = inliers & gt_valid

            gt_errors = np.linalg.norm(
                points2D - gt_projected, axis=1
            )

            reproj = gt_errors[valid_inliers]

            position_error = np.linalg.norm(
                pnp_center_gt - gt_position
            ) * 1000.0

            rotation_error = np.degrees(
                Rotation.from_matrix(
                    gt_rotation.T @ pnp_R_wc_gt
                ).magnitude()
            )

            if len(reproj):
                median = np.median(reproj)
                p90 = np.percentile(reproj, 90)
            else:
                median = float("nan")
                p90 = float("nan")

            print(
                f"{offset_ms:>7d} ms "
                f"{position_error:10.2f} mm "
                f"{rotation_error:9.3f}° "
                f"{median:10.3f} px "
                f"{p90:12.3f} px"
            )


if __name__ == "__main__":
    main()
