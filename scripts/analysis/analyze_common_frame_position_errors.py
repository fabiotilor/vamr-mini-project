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

FULL_MAP_PATH = DATA / "reconstruction_superpoint"
RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

EXPERIMENTS = ["before_gap", "after_gap", "control"]
RUN_NAME = "deduplicated_retrieval"


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def umeyama_alignment(source, target):
    """Fit target ~= scale * R @ source + translation."""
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


def camera_centers(reconstruction):
    centers = {}

    for image in reconstruction.images.values():
        pose = image.cam_from_world()
        R_cw = pose.rotation.matrix()
        t_cw = np.asarray(pose.translation)

        centers[image.name] = -R_cw.T @ t_cw

    return centers


def interpolate_gt(indices, rgb_ts, gt_ts, gt_positions):
    timestamps = rgb_ts[indices]

    positions = np.column_stack([
        np.interp(timestamps, gt_ts, gt_positions[:, axis])
        for axis in range(3)
    ])

    return positions


def print_residual_summary(label, residuals):
    norms = np.linalg.norm(residuals, axis=1)

    print(f"\n{label}")
    print(f"  Number of cameras: {len(norms)}")
    print(f"  Median residual:   {np.median(norms)*1000:.3f} mm")
    print(f"  Mean residual:     {np.mean(norms)*1000:.3f} mm")
    print(f"  P90 residual:      {np.percentile(norms, 90)*1000:.3f} mm")
    print(f"  Maximum residual:  {np.max(norms)*1000:.3f} mm")


def main():
    rgb_ts = np.loadtxt(
        RGB_TIMESTAMPS,
        dtype=np.int64,
    ) / 1e6

    gt = np.loadtxt(GROUND_TRUTH, comments="#")
    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]

    # ---------------------------------------------------------
    # 1. Load the original full SuperPoint map.
    # ---------------------------------------------------------

    print("=" * 80)
    print("COMMON REFERENCE MAP")
    print("=" * 80)

    full_map = pycolmap.Reconstruction(str(FULL_MAP_PATH))
    full_centers = camera_centers(full_map)

    full_names = list(full_centers)
    full_indices = np.array([frame_index(n) for n in full_names])

    full_map_positions = np.array([
        full_centers[n] for n in full_names
    ])

    full_gt_positions = interpolate_gt(
        full_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
    )

    # One common full-map -> GT alignment.
    global_scale, global_R, global_t = umeyama_alignment(
        full_map_positions,
        full_gt_positions,
    )

    full_aligned_gt = (
        global_scale * (global_R @ full_map_positions.T).T
        + global_t
    )

    print(f"Full-map registered cameras: {len(full_names)}")
    print(f"Common map-to-GT scale: {global_scale:.9f}")
    print(
        f"Common map-to-GT rotation angle: "
        f"{np.degrees(Rotation.from_matrix(global_R).magnitude()):.6f} deg"
    )

    print_residual_summary(
        "Full map alignment residuals",
        full_aligned_gt - full_gt_positions,
    )

    # ---------------------------------------------------------
    # 2. Align each leave-out map to the full map.
    # ---------------------------------------------------------

    all_rows = []

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 80)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 80)

        experiment_dir = EXPERIMENT_ROOT / experiment
        map_path = experiment_dir / "reconstruction"
        logs_path = (
            experiment_dir
            / RUN_NAME
            / "localization_results.txt_logs.pkl"
        )

        reconstruction = pycolmap.Reconstruction(str(map_path))
        leaveout_centers = camera_centers(reconstruction)

        common_names = sorted(
            set(leaveout_centers).intersection(full_centers)
        )

        if len(common_names) < 3:
            raise RuntimeError(
                f"Not enough shared cameras for {experiment}: "
                f"{len(common_names)}"
            )

        leaveout_shared = np.array([
            leaveout_centers[n] for n in common_names
        ])

        full_shared = np.array([
            full_centers[n] for n in common_names
        ])

        # Leave-out map -> full-map coordinate frame.
        local_scale, local_R, local_t = umeyama_alignment(
            leaveout_shared,
            full_shared,
        )

        shared_aligned = (
            local_scale * (local_R @ leaveout_shared.T).T
            + local_t
        )

        shared_residuals = shared_aligned - full_shared

        print(f"Leave-out map cameras: {len(leaveout_centers)}")
        print(f"Shared cameras: {len(common_names)}")
        print(f"Leave-out -> full-map scale: {local_scale:.9f}")
        print(
            "Leave-out -> full-map rotation angle: "
            f"{np.degrees(Rotation.from_matrix(local_R).magnitude()):.6f} deg"
        )

        print_residual_summary(
            "Shared-camera map-to-map alignment residuals",
            shared_residuals,
        )

        # -----------------------------------------------------
        # 3. Transform query PnP centres into the common GT frame.
        # -----------------------------------------------------

        with logs_path.open("rb") as f:
            logs = pickle.load(f)

        experiment_rows = []

        for name, entry in logs["loc"].items():
            cluster = entry["log_clusters"][entry["best_cluster"]]
            pnp_ret = cluster["PnP_ret"]

            if pnp_ret is None:
                continue

            pose = pnp_ret["cam_from_world"]

            R_cw = pose.rotation.matrix()
            t_cw = np.asarray(pose.translation)

            center_leaveout = -R_cw.T @ t_cw

            # Leave-out map -> full map.
            center_full = (
                local_scale * (local_R @ center_leaveout)
                + local_t
            )

            # Full map -> common GT frame.
            center_gt = (
                global_scale * (global_R @ center_full)
                + global_t
            )

            idx = frame_index(name)
            gt_position = interpolate_gt(
                np.array([idx]),
                rgb_ts,
                gt_ts,
                gt_positions,
            )[0]

            error = (center_gt - gt_position) * 1000.0

            row = {
                "experiment": experiment,
                "image": name,
                "frame_index": idx,
                "error_x_world_mm": error[0],
                "error_y_world_mm": error[1],
                "error_z_world_mm": error[2],
                "position_error_mm": np.linalg.norm(error),
            }

            experiment_rows.append(row)
            all_rows.append(row)

            print(
                f"{name}  "
                f"error={np.linalg.norm(error):7.2f} mm  "
                f"world=({error[0]:+7.2f},"
                f"{error[1]:+7.2f},"
                f"{error[2]:+7.2f})"
            )

        if experiment_rows:
            vectors = np.array([
                [
                    r["error_x_world_mm"],
                    r["error_y_world_mm"],
                    r["error_z_world_mm"],
                ]
                for r in experiment_rows
            ])

            mean_vector = vectors.mean(axis=0)
            magnitudes = np.linalg.norm(vectors, axis=1)
            coherence = (
                np.linalg.norm(mean_vector)
                / (np.mean(magnitudes) + 1e-12)
            )

            print("\nCommon-frame position-error summary:")
            print(f"  Median magnitude: {np.median(magnitudes):.3f} mm")
            print(f"  Mean magnitude:   {np.mean(magnitudes):.3f} mm")
            print(
                "  Mean vector:      "
                + np.array2string(mean_vector, precision=3)
            )
            print(f"  Directional coherence: {coherence:.4f}")

    # ---------------------------------------------------------
    # 4. Save results.
    # ---------------------------------------------------------

    output_path = DATA / "hloc" / "common_frame_position_errors.csv"

    fieldnames = [
        "experiment",
        "image",
        "frame_index",
        "error_x_world_mm",
        "error_y_world_mm",
        "error_z_world_mm",
        "position_error_mm",
    ]

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 80)
    print(f"Saved {len(all_rows)} query results:")
    print(output_path)


if __name__ == "__main__":
    main()
