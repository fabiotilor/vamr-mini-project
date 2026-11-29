#!/usr/bin/env python3

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
EXPERIMENT_ROOT = DATA / "leaveout_experiments"

RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

EXPERIMENTS = ["before_gap", "after_gap", "control"]


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def umeyama_alignment(source, target):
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

    rotations = Slerp(gt_ts, gt_rotations)(timestamps)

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


def summarize(label, vectors):
    vectors = np.asarray(vectors)
    magnitudes = np.linalg.norm(vectors, axis=1)

    mean_vector = vectors.mean(axis=0)
    coherence = (
        np.linalg.norm(mean_vector)
        / (magnitudes.mean() + 1e-12)
    )

    print(f"\n{label} (n={len(vectors)})")
    print(
        "  Mean vector: "
        + np.array2string(mean_vector, precision=3)
        + " mm"
    )
    print(f"  Median magnitude: {np.median(magnitudes):.3f} mm")
    print(f"  Mean magnitude:   {magnitudes.mean():.3f} mm")
    print(f"  P90 magnitude:    {np.percentile(magnitudes, 90):.3f} mm")
    print(f"  Directional coherence: {coherence:.3f}")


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
        print("\n" + "=" * 85)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 85)

        map_dir = EXPERIMENT_ROOT / experiment / "reconstruction"
        reconstruction = pycolmap.Reconstruction(str(map_dir))

        names, centers_map = load_map_poses(reconstruction)

        indices = np.array([frame_index(name) for name in names])

        gt_positions_map, _ = interpolate_gt(
            indices,
            rgb_ts,
            gt_ts,
            gt_positions,
            gt_rotations,
        )

        # Same Sim(3) alignment used in the query analysis.
        scale, R_align, translation = umeyama_alignment(
            centers_map,
            gt_positions_map,
        )

        centers_aligned = (
            scale * (R_align @ centers_map.T)
        ).T + translation

        # Residual convention: aligned map centre minus GT centre.
        residuals_mm = (
            centers_aligned - gt_positions_map
        ) * 1000.0

        magnitudes = np.linalg.norm(residuals_mm, axis=1)

        print(f"Registered map cameras: {len(names)}")
        print(f"Sim(3) scale: {scale:.9f}")

        summarize("ALL REFERENCE CAMERAS", residuals_mm)

        # Sort chronologically.
        order = np.argsort(indices)
        indices = indices[order]
        residuals_mm = residuals_mm[order]
        magnitudes = magnitudes[order]
        names = [names[i] for i in order]

        # Inspect residuals near the held-out region.
        if experiment == "before_gap":
            lo, hi = 1400, 1510
        elif experiment == "after_gap":
            lo, hi = 1580, 1680
        else:
            lo, hi = 450, 580

        selected = (indices >= lo) & (indices <= hi)

        summarize(
            f"REFERENCE CAMERAS NEAR HELD-OUT REGION ({lo}-{hi})",
            residuals_mm[selected],
        )

        print("\nChronological reference-camera residuals:")
        print(
            f"{'Frame':>7s} {'Magnitude':>11s} "
            f"{'X':>10s} {'Y':>10s} {'Z':>10s}"
        )

        for idx, magnitude, residual in zip(
            indices[selected],
            magnitudes[selected],
            residuals_mm[selected],
        ):
            print(
                f"{idx:7d} {magnitude:10.2f} "
                f"{residual[0]:+10.2f} "
                f"{residual[1]:+10.2f} "
                f"{residual[2]:+10.2f}"
            )

        for name, idx, residual, magnitude in zip(
            names,
            indices,
            residuals_mm,
            magnitudes,
        ):
            all_rows.append({
                "experiment": experiment,
                "image": name,
                "frame_index": int(idx),
                "error_x_world_mm": residual[0],
                "error_y_world_mm": residual[1],
                "error_z_world_mm": residual[2],
                "position_error_mm": magnitude,
            })

    output_path = DATA / "hloc" / "reference_trajectory_residuals.csv"

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "image",
                "frame_index",
                "error_x_world_mm",
                "error_y_world_mm",
                "error_z_world_mm",
                "position_error_mm",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 85)
    print(f"Saved {len(all_rows)} reference-camera residuals:")
    print(output_path)


if __name__ == "__main__":
    main()
