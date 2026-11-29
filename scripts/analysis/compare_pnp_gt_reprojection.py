import pickle
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from evaluate_deduplicated_pnp import (
    ROOT,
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


TARGETS = [
    "frame_0000001527.png",
    "frame_0000001587.png",
]


def project_points(camera, R_cw, t_cw, points3D):
    """Project map-frame 3D points into the image using PyCOLMAP."""
    points_camera = (R_cw @ points3D.T).T + t_cw

    depths = points_camera[:, 2]
    valid = depths > 1e-8

    projected = np.full((len(points3D), 2), np.nan)

    if np.any(valid):
        projected[valid] = camera.img_from_cam(
            np.ascontiguousarray(points_camera[valid], dtype=np.float64)
        )

    return projected, valid


def error_statistics(observed, projected, valid):
    errors = np.full(len(observed), np.nan)

    if np.any(valid):
        errors[valid] = np.linalg.norm(
            observed[valid] - projected[valid],
            axis=1,
        )

    finite = errors[np.isfinite(errors)]

    if len(finite) == 0:
        return errors, None

    stats = {
        "count": len(finite),
        "median": np.median(finite),
        "mean": np.mean(finite),
        "p90": np.percentile(finite, 90),
        "p95": np.percentile(finite, 95),
        "max": np.max(finite),
    }

    return errors, stats


def print_stats(label, stats, total):
    print(f"\n{label}")

    if stats is None:
        print("  No valid projections")
        return

    print(f"  Valid projections: {stats['count']}/{total}")
    print(f"  Median: {stats['median']:.3f} px")
    print(f"  Mean:   {stats['mean']:.3f} px")
    print(f"  P90:    {stats['p90']:.3f} px")
    print(f"  P95:    {stats['p95']:.3f} px")
    print(f"  Max:    {stats['max']:.3f} px")


def rotation_error_degrees(R1, R2):
    relative = R1.T @ R2
    return np.degrees(
        Rotation.from_matrix(relative).magnitude()
    )


def main():
    print("Loading logs and reconstruction...")

    with LOGS_PATH.open("rb") as f:
        logs = pickle.load(f)

    reconstruction = pycolmap.Reconstruction(str(MAP))

    print("Loading ground truth...")

    rgb_ts = np.loadtxt(
        RGB_TIMESTAMPS,
        dtype=np.int64,
    ) / 1e6

    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    # Reproduce the exact map-to-GT Sim(3) alignment.
    map_centers = []
    map_indices = []

    for image in reconstruction.images.values():
        pose = image.cam_from_world()

        R_wc = pose.rotation.matrix().T
        t_cw = np.asarray(pose.translation)

        center = -R_wc @ t_cw

        map_centers.append(center)
        map_indices.append(frame_index(image.name))

    map_centers = np.asarray(map_centers)
    map_indices = np.asarray(map_indices)

    map_gt_positions, _ = interpolate_gt(
        map_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    scale, R_align, translation = umeyama_alignment(
        map_centers,
        map_gt_positions,
    )

    print(f"Map images: {len(map_centers)}")
    print(f"Map points: {len(reconstruction.points3D)}")
    print(f"Sim(3) scale: {scale:.9f}")
    print("Alignment rotation:")
    print(np.round(R_align, 6))
    print("Alignment translation:")
    print(np.round(translation, 6))

    options = make_estimation_options()

    for name in TARGETS:
        print("\n" + "=" * 78)
        print(name)
        print("=" * 78)

        entry = logs["loc"][name]
        cluster = entry["log_clusters"][entry["best_cluster"]]

        candidates, keypoint_xy = build_candidates(cluster)

        points2D, points3D, support, tied = select_correspondences(
            candidates,
            keypoint_xy,
            reconstruction,
            min_support=1,
        )

        points2D = np.asarray(points2D, dtype=float)
        points3D = np.asarray(points3D, dtype=float)

        camera = cluster["PnP_ret"]["camera"]

        print(f"Correspondences: {len(points2D)}")
        print(f"Rejected ties: {tied}")
        print(f"Camera model: {camera.model_name}")
        print(f"Camera parameters: {camera.params}")

        # Re-estimate using the same deduplicated correspondences.
        ret = pycolmap.estimate_and_refine_absolute_pose(
            points2D,
            points3D,
            camera,
            estimation_options=options,
        )

        if ret is None:
            print("PnP failed.")
            continue

        pnp_pose = ret["cam_from_world"]
        pnp_R_cw = pnp_pose.rotation.matrix()
        pnp_t_cw = np.asarray(pnp_pose.translation)

        pnp_R_wc = pnp_R_cw.T
        pnp_center_map = -pnp_R_wc @ pnp_t_cw

        inlier_mask = np.asarray(
            ret["inlier_mask"],
            dtype=bool,
        )

        # Interpolate the query's GT pose.
        index = frame_index(name)

        gt_position, gt_rotation = interpolate_gt(
            np.array([index]),
            rgb_ts,
            gt_ts,
            gt_positions,
            gt_rotations,
        )

        gt_position = gt_position[0]
        gt_rotation = gt_rotation[0]

        # Transform GT pose into the SuperPoint map coordinate system.
        gt_center_map = (
            R_align.T @ (gt_position - translation)
        ) / scale

        gt_R_wc_map = R_align.T @ gt_rotation
        gt_R_cw_map = gt_R_wc_map.T

        gt_t_cw_map = -gt_R_cw_map @ gt_center_map

        # Project all correspondences with both poses.
        pnp_projected, pnp_valid = project_points(
            camera,
            pnp_R_cw,
            pnp_t_cw,
            points3D,
        )

        gt_projected, gt_valid = project_points(
            camera,
            gt_R_cw_map,
            gt_t_cw_map,
            points3D,
        )

        pnp_errors, pnp_stats = error_statistics(
            points2D,
            pnp_projected,
            pnp_valid,
        )

        gt_errors, gt_stats = error_statistics(
            points2D,
            gt_projected,
            gt_valid,
        )

        print(f"\nPnP inliers: {inlier_mask.sum()}/{len(points2D)}")

        print_stats(
            "PnP reprojection error, all correspondences:",
            pnp_stats,
            len(points2D),
        )

        print_stats(
            "GT reprojection error, all correspondences:",
            gt_stats,
            len(points2D),
        )

        print_stats(
            "PnP reprojection error, PnP inliers:",
            error_statistics(
                points2D[inlier_mask],
                pnp_projected[inlier_mask],
                pnp_valid[inlier_mask],
            )[1],
            int(inlier_mask.sum()),
        )

        print_stats(
            "GT reprojection error, same PnP inliers:",
            error_statistics(
                points2D[inlier_mask],
                gt_projected[inlier_mask],
                gt_valid[inlier_mask],
            )[1],
            int(inlier_mask.sum()),
        )

        # Compare estimated PnP pose with GT in the GT coordinate frame.
        pnp_center_gt = (
            scale * R_align @ pnp_center_map + translation
        )

        pnp_rotation_gt = R_align @ pnp_R_wc

        position_difference = np.linalg.norm(
            pnp_center_gt - gt_position
        )

        rotation_difference = rotation_error_degrees(
            gt_rotation,
            pnp_rotation_gt,
        )

        print("\nPose comparison:")
        print(
            f"  Position difference: "
            f"{position_difference * 1000:.3f} mm"
        )
        print(
            f"  Rotation difference: "
            f"{rotation_difference:.4f} deg"
        )

        print("\nCamera centres in GT coordinates:")
        print("  GT: ", np.round(gt_position, 6))
        print("  PnP:", np.round(pnp_center_gt, 6))

        print("\nCamera centres in map coordinates:")
        print("  GT: ", np.round(gt_center_map, 6))
        print("  PnP:", np.round(pnp_center_map, 6))

        # How many GT-visible points are behind the estimated camera?
        print("\nPoints behind camera:")
        print(f"  PnP: {np.sum(~pnp_valid)}/{len(points3D)}")
        print(f"  GT:  {np.sum(~gt_valid)}/{len(points3D)}")


if __name__ == "__main__":
    main()
