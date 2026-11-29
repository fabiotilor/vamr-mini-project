#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
EXPERIMENT_ROOT = DATA / "leaveout_experiments"

RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

EXPERIMENTS = ["before_gap", "after_gap", "control"]
RUN_NAME = "deduplicated_retrieval"

# Previously estimated from reference images.
# Do not refit this correction using held-out query images.
COMMON_ROTATION_VECTOR_DEG = np.array([
    -1.598453,
     1.457128,
     0.308884,
], dtype=np.float64)

R0 = Rotation.from_rotvec(
    np.deg2rad(COMMON_ROTATION_VECTOR_DEG)
)


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def umeyama_alignment(source, target):
    """Fit a similarity transform mapping source points to target points."""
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

    scale = (
        np.sum(singular_values * np.diag(correction)) / variance
    )

    translation = mu_t - scale * R @ mu_s

    return scale, R, translation


def interpolate_gt(indices, rgb_ts, gt_ts, gt_positions, gt_rotations):
    timestamps = rgb_ts[indices]

    positions = np.column_stack([
        np.interp(timestamps, gt_ts, gt_positions[:, axis])
        for axis in range(3)
    ])

    slerp = Slerp(gt_ts, gt_rotations)
    rotations = slerp(timestamps)

    return positions, rotations


def load_map_poses(reconstruction):
    names = []
    centers = []

    for image in reconstruction.images.values():
        pose = image.cam_from_world()

        R_cw = pose.rotation.matrix()
        t_cw = np.asarray(pose.translation)

        names.append(image.name)
        centers.append(-R_cw.T @ t_cw)

    return names, np.asarray(centers)


def project_points(camera, R_cw, t_cw, points3D):
    points_camera = (R_cw @ points3D.T).T + t_cw

    valid = points_camera[:, 2] > 1e-8
    projected = np.full((len(points3D), 2), np.nan)

    if np.any(valid):
        projected[valid] = camera.img_from_cam(
            np.ascontiguousarray(
                points_camera[valid],
                dtype=np.float64,
            )
        )

    return projected, valid


def residual_statistics(observed, projected, valid):
    residuals = np.full_like(observed, np.nan, dtype=np.float64)
    residuals[valid] = observed[valid] - projected[valid]

    errors = np.linalg.norm(residuals, axis=1)
    finite = np.isfinite(errors)

    if not np.any(finite):
        return None

    vectors = residuals[finite]
    magnitudes = errors[finite]
    mean_vector = np.mean(vectors, axis=0)

    return {
        "count": int(finite.sum()),
        "median": float(np.median(magnitudes)),
        "mean": float(np.mean(magnitudes)),
        "p90": float(np.percentile(magnitudes, 90)),
        "p95": float(np.percentile(magnitudes, 95)),
        "mean_dx": float(mean_vector[0]),
        "mean_dy": float(mean_vector[1]),
        "mean_vector_magnitude": float(np.linalg.norm(mean_vector)),
        "vector_coherence": float(
            np.linalg.norm(mean_vector)
            / (np.mean(magnitudes) + 1e-12)
        ),
    }


def print_residual(label, stats):
    print(f"  {label:25s}", end="")

    if stats is None:
        print("No valid projections")
        return

    print(
        f"median={stats['median']:7.2f}px  "
        f"mean={stats['mean']:7.2f}px  "
        f"vector=({stats['mean_dx']:7.2f},"
        f"{stats['mean_dy']:7.2f})  "
        f"coh={stats['vector_coherence']:.3f}  "
        f"valid={stats['count']}"
    )


def main():
    print("Common rotation correction:")
    print("  Rotation vector (degrees):", COMMON_ROTATION_VECTOR_DEG)
    print(f"  Magnitude: {np.degrees(R0.magnitude()):.6f} deg")
    print("  Applied as: R_gt_wc_map @ R0.inv().as_matrix()")
    print("  GT camera centres remain unchanged.")

    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    all_rows = []

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 110)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 110)

        experiment_dir = EXPERIMENT_ROOT / experiment
        run_dir = experiment_dir / RUN_NAME

        map_dir = experiment_dir / "reconstruction"
        logs_path = run_dir / "localization_results.txt_logs.pkl"

        if not map_dir.exists():
            raise FileNotFoundError(map_dir)
        if not logs_path.exists():
            raise FileNotFoundError(logs_path)

        reconstruction = pycolmap.Reconstruction(str(map_dir))

        map_names, map_centers = load_map_poses(reconstruction)
        map_indices = np.array([frame_index(n) for n in map_names])

        map_gt_positions, _ = interpolate_gt(
            map_indices,
            rgb_ts,
            gt_ts,
            gt_positions,
            gt_rotations,
        )

        # Fit Sim(3) using retained map images only.
        scale, R_align, translation = umeyama_alignment(
            map_centers,
            map_gt_positions,
        )

        print(f"Map images: {len(map_names)}")
        print(f"Map points: {len(reconstruction.points3D)}")
        print(f"Sim(3) scale: {scale:.9f}")

        with logs_path.open("rb") as f:
            logs = pickle.load(f)

        experiment_rows = []

        for name, entry in logs["loc"].items():
            clusters = entry["log_clusters"]
            cluster = clusters[entry["best_cluster"]]

            pnp_ret = cluster["PnP_ret"]
            if pnp_ret is None:
                continue

            mask = np.asarray(pnp_ret["inlier_mask"], dtype=bool)

            point_ids = np.asarray(
                cluster["points3D_ids"],
                dtype=np.int64,
            )

            points2D = np.asarray(
                cluster["keypoints_query"],
                dtype=np.float64,
            )

            if not (
                len(mask) == len(point_ids) == len(points2D)
            ):
                raise RuntimeError(
                    f"Correspondence length mismatch for {name}"
                )

            # Use precisely the same PnP inliers for all three poses.
            inlier_ids = point_ids[mask]
            inlier_2D = points2D[mask]

            points3D = np.asarray([
                reconstruction.points3D[int(pid)].xyz
                for pid in inlier_ids
            ], dtype=np.float64)

            camera = pnp_ret["camera"]
            pnp_pose = pnp_ret["cam_from_world"]

            # ------------------------------------------------------
            # 1. PnP pose
            # ------------------------------------------------------
            pnp_R_cw = pnp_pose.rotation.matrix()
            pnp_t_cw = np.asarray(pnp_pose.translation)

            pnp_projected, pnp_valid = project_points(
                camera,
                pnp_R_cw,
                pnp_t_cw,
                points3D,
            )

            pnp_stats = residual_statistics(
                inlier_2D,
                pnp_projected,
                pnp_valid,
            )

            # ------------------------------------------------------
            # 2. Original GT pose
            # ------------------------------------------------------
            idx = frame_index(name)

            gt_position, gt_rotation = interpolate_gt(
                np.array([idx]),
                rgb_ts,
                gt_ts,
                gt_positions,
                gt_rotations,
            )

            gt_position = gt_position[0]
            gt_R_wc_world = gt_rotation.as_matrix()[0]

            # Convert GT camera pose to this experiment's map frame.
            gt_center_map = (
                R_align.T @ (gt_position - translation)
            ) / scale

            gt_R_wc_map = R_align.T @ gt_R_wc_world

            gt_R_cw_map = gt_R_wc_map.T
            gt_t_cw_map = -gt_R_cw_map @ gt_center_map

            gt_projected, gt_valid = project_points(
                camera,
                gt_R_cw_map,
                gt_t_cw_map,
                points3D,
            )

            gt_stats = residual_statistics(
                inlier_2D,
                gt_projected,
                gt_valid,
            )

            # ------------------------------------------------------
            # 3. Rotation-corrected GT pose
            # ------------------------------------------------------
            # Exact convention from analyze_systematic_pose_errors.py.
            # The GT camera centre is deliberately not changed.
            gt_R_wc_corrected = (
                gt_R_wc_map @ R0.inv().as_matrix()
            )

            gt_R_cw_corrected = gt_R_wc_corrected.T
            gt_t_cw_corrected = (
                -gt_R_cw_corrected @ gt_center_map
            )

            corrected_projected, corrected_valid = project_points(
                camera,
                gt_R_cw_corrected,
                gt_t_cw_corrected,
                points3D,
            )

            corrected_stats = residual_statistics(
                inlier_2D,
                corrected_projected,
                corrected_valid,
            )

            if (
                pnp_stats is None
                or gt_stats is None
                or corrected_stats is None
            ):
                print(f"{name}: insufficient valid projections")
                continue

            # ------------------------------------------------------
            # Position and orientation errors remain unchanged.
            # This is a rotation-only reprojection experiment.
            # ------------------------------------------------------
            pnp_R_wc = pnp_R_cw.T
            pnp_center_map = -pnp_R_wc @ pnp_t_cw

            pnp_center_gt = (
                scale * (R_align @ pnp_center_map) + translation
            )

            pnp_rotation_gt = R_align @ pnp_R_wc

            position_error_mm = (
                np.linalg.norm(pnp_center_gt - gt_position) * 1000
            )

            rotation_error_deg = np.degrees(
                Rotation.from_matrix(
                    gt_R_wc_world.T @ pnp_rotation_gt
                ).magnitude()
            )

            row = {
                "experiment": experiment,
                "image": name,
                "inliers": int(mask.sum()),
                "position_error_mm": position_error_mm,
                "rotation_error_deg": rotation_error_deg,

                "pnp_median_px": pnp_stats["median"],
                "pnp_mean_px": pnp_stats["mean"],

                "gt_median_px": gt_stats["median"],
                "gt_mean_px": gt_stats["mean"],
                "gt_mean_dx_px": gt_stats["mean_dx"],
                "gt_mean_dy_px": gt_stats["mean_dy"],
                "gt_vector_coherence": gt_stats["vector_coherence"],

                "corrected_gt_median_px": corrected_stats["median"],
                "corrected_gt_mean_px": corrected_stats["mean"],
                "corrected_gt_mean_dx_px": corrected_stats["mean_dx"],
                "corrected_gt_mean_dy_px": corrected_stats["mean_dy"],
                "corrected_gt_vector_coherence": corrected_stats["vector_coherence"],

                "gt_valid_fraction": gt_stats["count"] / len(inlier_2D),
                "corrected_gt_valid_fraction": (
                    corrected_stats["count"] / len(inlier_2D)
                ),
            }

            experiment_rows.append(row)
            all_rows.append(row)

            print(
                f"\n{name}  "
                f"inliers={mask.sum():4d}  "
                f"position={position_error_mm:7.2f}mm  "
                f"rotation={rotation_error_deg:6.3f}deg"
            )

            print_residual("PnP:", pnp_stats)
            print_residual("Original GT:", gt_stats)
            print_residual("Corrected GT:", corrected_stats)

        if experiment_rows:
            print("\nEXPERIMENT MEDIANS")

            keys = [
                ("position_error_mm", "Position error (mm)"),
                ("pnp_median_px", "PnP median (px)"),
                ("gt_median_px", "Original GT median (px)"),
                ("corrected_gt_median_px", "Corrected GT median (px)"),
                ("gt_mean_dx_px", "Original GT mean dx (px)"),
                ("gt_mean_dy_px", "Original GT mean dy (px)"),
                ("corrected_gt_mean_dx_px", "Corrected GT mean dx (px)"),
                ("corrected_gt_mean_dy_px", "Corrected GT mean dy (px)"),
            ]

            for key, label in keys:
                values = np.array([r[key] for r in experiment_rows])
                print(f"  {label:30s}: {np.median(values):9.3f}")

            improvement = np.array([
                r["gt_median_px"] - r["corrected_gt_median_px"]
                for r in experiment_rows
            ])

            print(
                f"  Median GT improvement:         "
                f"{np.median(improvement):9.3f} px"
            )

    output_path = (
        DATA / "hloc" / "leaveout_reprojection_rotation_corrected.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=all_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 110)
    print(f"Saved {len(all_rows)} query results to:")
    print(output_path)


if __name__ == "__main__":
    main()
