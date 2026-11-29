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

COMMON_ROTATION_VECTOR_DEG = np.array([
    -1.598453,
     1.457128,
     0.308884,
], dtype=np.float64)

R0 = Rotation.from_rotvec(
    np.deg2rad(COMMON_ROTATION_VECTOR_DEG)
)

R0_INV = R0.inv().as_matrix()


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


def angular_error_deg(R_reference, R_estimated):
    relative = R_reference.T @ R_estimated
    return np.degrees(
        Rotation.from_matrix(relative).magnitude()
    )


def main():
    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    slerp = Slerp(gt_ts, gt_rotations)

    all_rows = []

    print("Common rotation correction:")
    print("  Rotation vector:", COMMON_ROTATION_VECTOR_DEG)
    print(f"  Magnitude: {np.degrees(R0.magnitude()):.6f} deg")
    print("  Corrected GT orientation = GT orientation @ R0.inv()")
    print("  GT camera centres remain unchanged.")

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 76)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 76)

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

        map_gt_positions = np.column_stack([
            np.interp(rgb_ts[map_indices], gt_ts, gt_positions[:, axis])
            for axis in range(3)
        ])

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
            clusters = entry["log_clusters"]
            cluster = clusters[entry["best_cluster"]]
            pnp_ret = cluster["PnP_ret"]

            if pnp_ret is None:
                continue

            idx = frame_index(name)
            timestamp = rgb_ts[idx]

            gt_rotation = slerp([timestamp])[0]
            R_gt_world = gt_rotation.as_matrix()

            pnp_pose = pnp_ret["cam_from_world"]
            R_pnp_cw_map = pnp_pose.rotation.matrix()
            R_pnp_wc_map = R_pnp_cw_map.T

            # Transform PnP orientation from map coordinates to world.
            R_pnp_wc_world = R_align @ R_pnp_wc_map

            # Original GT orientation.
            original_error = angular_error_deg(
                R_gt_world,
                R_pnp_wc_world,
            )

            # Apply the independently estimated camera-frame correction.
            # This is the same correction used in the reprojection test.
            R_gt_corrected_world = R_gt_world @ R0_INV

            corrected_error = angular_error_deg(
                R_gt_corrected_world,
                R_pnp_wc_world,
            )

            row = {
                "experiment": experiment,
                "image": name,
                "original_rotation_error_deg": original_error,
                "corrected_rotation_error_deg": corrected_error,
                "rotation_error_improvement_deg": (
                    original_error - corrected_error
                ),
            }

            experiment_rows.append(row)
            all_rows.append(row)

            print(
                f"{name}  "
                f"original={original_error:7.3f} deg  "
                f"corrected={corrected_error:7.3f} deg  "
                f"improvement={original_error - corrected_error:+7.3f} deg"
            )

        if experiment_rows:
            original = np.array([
                row["original_rotation_error_deg"]
                for row in experiment_rows
            ])

            corrected = np.array([
                row["corrected_rotation_error_deg"]
                for row in experiment_rows
            ])

            improvement = original - corrected

            print("\nEXPERIMENT SUMMARY")
            print(f"Queries:                    {len(experiment_rows)}")
            print(f"Original median:            {np.median(original):.4f} deg")
            print(f"Corrected median:           {np.median(corrected):.4f} deg")
            print(f"Median improvement:         {np.median(improvement):+.4f} deg")
            print(f"Original mean:              {np.mean(original):.4f} deg")
            print(f"Corrected mean:             {np.mean(corrected):.4f} deg")

    output_path = (
        DATA / "hloc" / "leaveout_rotation_error_comparison.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "image",
                "original_rotation_error_deg",
                "corrected_rotation_error_deg",
                "rotation_error_improvement_deg",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 76)
    print(f"Saved {len(all_rows)} query results to:")
    print(output_path)


if __name__ == "__main__":
    main()
