#!/usr/bin/env python3

import csv
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
EXPERIMENT_ROOT = DATA / "leaveout_experiments"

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


def main():
    rgb_ts = np.loadtxt(
        DATA / "images_timestamps.txt",
        dtype=np.int64,
    ) / 1e6

    gt = np.loadtxt(
        DATA / "stamped_groundtruth.txt",
        comments="#",
    )

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]

    all_rows = []

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 85)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 85)

        reconstruction = pycolmap.Reconstruction(
            str(EXPERIMENT_ROOT / experiment / "reconstruction")
        )

        records = []

        for image in reconstruction.images.values():
            pose = image.cam_from_world()

            R_cw = pose.rotation.matrix()
            t_cw = np.asarray(pose.translation)
            center = -R_cw.T @ t_cw

            idx = frame_index(image.name)
            timestamp = rgb_ts[idx]

            gt_position = np.array([
                np.interp(timestamp, gt_ts, gt_positions[:, axis])
                for axis in range(3)
            ])

            records.append({
                "name": image.name,
                "frame": idx,
                "center": center,
                "gt": gt_position,
            })

        records.sort(key=lambda x: x["frame"])

        centers = np.array([r["center"] for r in records])
        gt_positions_local = np.array([r["gt"] for r in records])
        frames = np.array([r["frame"] for r in records])

        # Interleaved temporal split.
        # Even-ranked cameras fit Sim(3).
        # Odd-ranked cameras are independent validation cameras.
        ranks = np.arange(len(records))
        train = ranks % 2 == 0
        test = ~train

        scale, R_align, translation = umeyama_alignment(
            centers[train],
            gt_positions_local[train],
        )

        aligned = (
            scale * (R_align @ centers.T)
        ).T + translation

        errors_mm = (
            aligned - gt_positions_local
        ) * 1000.0

        train_norms = np.linalg.norm(errors_mm[train], axis=1)
        test_norms = np.linalg.norm(errors_mm[test], axis=1)

        print(f"Map cameras: {len(records)}")
        print(f"Alignment cameras: {train.sum()}")
        print(f"Validation cameras: {test.sum()}")
        print(f"Sim(3) scale: {scale:.9f}")

        print("\nIN-SAMPLE ALIGNMENT CAMERAS")
        print(f"Median: {np.median(train_norms):.3f} mm")
        print(f"P90:    {np.percentile(train_norms, 90):.3f} mm")

        print("\nINDEPENDENT VALIDATION CAMERAS")
        print(f"Median: {np.median(test_norms):.3f} mm")
        print(f"Mean:   {np.mean(test_norms):.3f} mm")
        print(f"P90:    {np.percentile(test_norms, 90):.3f} mm")
        print(f"Maximum:{np.max(test_norms):.3f} mm")

        if experiment == "before_gap":
            lo, hi = 1400, 1510
        elif experiment == "after_gap":
            lo, hi = 1580, 1680
        else:
            lo, hi = 450, 580

        local = test & (frames >= lo) & (frames <= hi)
        local_norms = np.linalg.norm(errors_mm[local], axis=1)

        print(f"\nLOCAL VALIDATION CAMERAS ({lo}-{hi})")
        print(f"Count:  {local.sum()}")

        if local.sum():
            print(f"Median: {np.median(local_norms):.3f} mm")
            print(f"Mean:   {np.mean(local_norms):.3f} mm")
            print(f"P90:    {np.percentile(local_norms, 90):.3f} mm")

        print("\nChronological validation residuals:")
        print(
            f"{'Frame':>7s} {'Magnitude':>11s} "
            f"{'X':>10s} {'Y':>10s} {'Z':>10s}"
        )

        for i in np.flatnonzero(local):
            vector = errors_mm[i]
            magnitude = np.linalg.norm(vector)

            print(
                f"{frames[i]:7d} {magnitude:10.2f} "
                f"{vector[0]:+10.2f} "
                f"{vector[1]:+10.2f} "
                f"{vector[2]:+10.2f}"
            )

        for i, record in enumerate(records):
            all_rows.append({
                "experiment": experiment,
                "image": record["name"],
                "frame_index": record["frame"],
                "split": "alignment" if train[i] else "validation",
                "error_x_world_mm": errors_mm[i, 0],
                "error_y_world_mm": errors_mm[i, 1],
                "error_z_world_mm": errors_mm[i, 2],
                "position_error_mm": np.linalg.norm(errors_mm[i]),
            })

    output = DATA / "hloc" / "reference_alignment_validation.csv"

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "image",
                "frame_index",
                "split",
                "error_x_world_mm",
                "error_y_world_mm",
                "error_z_world_mm",
                "position_error_mm",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
