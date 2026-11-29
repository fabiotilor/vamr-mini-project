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


def vector_statistics(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)

    mean_vector = np.mean(vectors, axis=0)
    magnitudes = np.linalg.norm(vectors, axis=1)

    mean_magnitude = np.mean(magnitudes)
    mean_vector_magnitude = np.linalg.norm(mean_vector)

    coherence = mean_vector_magnitude / (mean_magnitude + 1e-12)

    return {
        "mean_vector": mean_vector,
        "median_magnitude": np.median(magnitudes),
        "mean_magnitude": mean_magnitude,
        "mean_vector_magnitude": mean_vector_magnitude,
        "coherence": coherence,
    }


def print_vector_summary(label, vectors):
    stats = vector_statistics(vectors)
    v = stats["mean_vector"]

    print(f"\n{label}")
    print(
        f"  Mean vector:             "
        f"({v[0]:+8.3f}, {v[1]:+8.3f}, {v[2]:+8.3f}) mm"
    )
    print(
        f"  Median error magnitude:  "
        f"{stats['median_magnitude']:.3f} mm"
    )
    print(
        f"  Mean error magnitude:    "
        f"{stats['mean_magnitude']:.3f} mm"
    )
    print(
        f"  Mean vector magnitude:   "
        f"{stats['mean_vector_magnitude']:.3f} mm"
    )
    print(
        f"  Directional coherence:   "
        f"{stats['coherence']:.3f}"
    )


def main():
    rgb_ts = np.loadtxt(
        RGB_TIMESTAMPS,
        dtype=np.int64,
    ) / 1e6

    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    all_rows = []

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 78)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 78)

        experiment_dir = EXPERIMENT_ROOT / experiment
        map_dir = experiment_dir / "reconstruction"
        logs_path = (
            experiment_dir
            / RUN_NAME
            / "localization_results.txt_logs.pkl"
        )

        reconstruction = pycolmap.Reconstruction(str(map_dir))

        map_names, map_centers = load_map_poses(reconstruction)
        map_indices = np.array([
            frame_index(name) for name in map_names
        ])

        map_gt_positions, _ = interpolate_gt(
            map_indices,
            rgb_ts,
            gt_ts,
            gt_positions,
            gt_rotations,
        )

        # Alignment uses retained map cameras only.
        scale, R_align, translation = umeyama_alignment(
            map_centers,
            map_gt_positions,
        )

        print(f"Map images: {len(map_names)}")
        print(f"Sim(3) scale: {scale:.9f}")

        with logs_path.open("rb") as f:
            logs = pickle.load(f)

        experiment_rows = []

        for name, entry in logs["loc"].items():
            cluster = entry["log_clusters"][entry["best_cluster"]]
            pnp_ret = cluster["PnP_ret"]

            if pnp_ret is None:
                continue

            idx = frame_index(name)

            gt_position, gt_rotation = interpolate_gt(
                np.array([idx]),
                rgb_ts,
                gt_ts,
                gt_positions,
                gt_rotations,
            )

            gt_position = gt_position[0]
            R_gt_wc_world = gt_rotation.as_matrix()[0]

            # PnP camera centre in map coordinates.
            pnp_pose = pnp_ret["cam_from_world"]
            R_pnp_cw_map = pnp_pose.rotation.matrix()
            t_pnp_cw_map = np.asarray(pnp_pose.translation)

            R_pnp_wc_map = R_pnp_cw_map.T
            pnp_center_map = -R_pnp_wc_map @ t_pnp_cw_map

            # Convert PnP camera centre into GT/world coordinates.
            pnp_center_world = (
                scale * (R_align @ pnp_center_map) + translation
            )

            # Error vector: PnP minus GT.
            error_world_m = pnp_center_world - gt_position
            error_world_mm = error_world_m * 1000.0

            # Express the same physical vector in the original GT
            # camera coordinate frame.
            error_camera_mm = (
                R_gt_wc_world.T @ error_world_mm
            )

            position_error_mm = np.linalg.norm(error_world_mm)

            row = {
                "experiment": experiment,
                "image": name,
                "frame_index": idx,
                "error_x_world_mm": error_world_mm[0],
                "error_y_world_mm": error_world_mm[1],
                "error_z_world_mm": error_world_mm[2],
                "error_x_camera_mm": error_camera_mm[0],
                "error_y_camera_mm": error_camera_mm[1],
                "error_z_camera_mm": error_camera_mm[2],
                "position_error_mm": position_error_mm,
            }

            experiment_rows.append(row)
            all_rows.append(row)

            print(
                f"{name}  "
                f"error={position_error_mm:7.2f} mm  "
                f"world=({error_world_mm[0]:+7.2f},"
                f"{error_world_mm[1]:+7.2f},"
                f"{error_world_mm[2]:+7.2f})  "
                f"camera=({error_camera_mm[0]:+7.2f},"
                f"{error_camera_mm[1]:+7.2f},"
                f"{error_camera_mm[2]:+7.2f})"
            )

        if experiment_rows:
            world_vectors = np.array([
                [
                    row["error_x_world_mm"],
                    row["error_y_world_mm"],
                    row["error_z_world_mm"],
                ]
                for row in experiment_rows
            ])

            camera_vectors = np.array([
                [
                    row["error_x_camera_mm"],
                    row["error_y_camera_mm"],
                    row["error_z_camera_mm"],
                ]
                for row in experiment_rows
            ])

            print_vector_summary(
                "WORLD-FRAME POSITION ERRORS",
                world_vectors,
            )

            print_vector_summary(
                "GT CAMERA-FRAME POSITION ERRORS",
                camera_vectors,
            )

    output_path = (
        DATA / "hloc" / "leaveout_position_vectors.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "experiment",
        "image",
        "frame_index",
        "error_x_world_mm",
        "error_y_world_mm",
        "error_z_world_mm",
        "error_x_camera_mm",
        "error_y_camera_mm",
        "error_z_camera_mm",
        "position_error_mm",
    ]

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 78)
    print(f"Saved {len(all_rows)} query results to:")
    print(output_path)


if __name__ == "__main__":
    main()
