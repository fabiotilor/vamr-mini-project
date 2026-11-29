from pathlib import Path
import csv
import sys

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path("data/01_peanuts_light")
MAP = ROOT / "reconstruction_superpoint"

RGB_TIMESTAMPS = ROOT / "images_timestamps.txt"
GROUND_TRUTH = ROOT / "stamped_groundtruth.txt"

LOCALIZATION = ROOT / "hloc/localization_superpoint_results.txt"
SUMMARY = ROOT / "hloc/localization_superpoint_summary.csv"
OUTPUT = ROOT / "hloc/localization_superpoint_pose_errors.csv"


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def load_map_poses(path):
    reconstruction = pycolmap.Reconstruction(str(path))

    names = []
    centers = []
    rotations_wc = []

    for image in reconstruction.images.values():
        pose = image.cam_from_world()
        R_cw = pose.rotation.matrix()
        t_cw = np.asarray(pose.translation)

        names.append(image.name)
        rotations_wc.append(R_cw.T)
        centers.append(-R_cw.T @ t_cw)

    return names, np.asarray(centers), np.asarray(rotations_wc)


def load_query_poses(path):
    names = []
    centers = []
    rotations_wc = []

    for line in path.read_text().splitlines():
        fields = line.split()

        if len(fields) != 8:
            continue

        name = fields[0]
        qw, qx, qy, qz = map(float, fields[1:5])
        t = np.array(list(map(float, fields[5:8])))

        R_cw = Rotation.from_quat(
            [qx, qy, qz, qw]
        ).as_matrix()

        R_wc = R_cw.T
        center = -R_wc @ t

        names.append(name)
        centers.append(center)
        rotations_wc.append(R_wc)

    return names, np.asarray(centers), np.asarray(rotations_wc)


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

    scale = np.sum(singular_values * np.diag(correction)) / variance
    translation = mu_t - scale * R @ mu_s

    return scale, R, translation


def interpolate_gt(indices, rgb_ts, gt_ts, gt_positions, gt_rotations):
    timestamps = rgb_ts[indices]

    positions = np.column_stack([
        np.interp(timestamps, gt_ts, gt_positions[:, axis])
        for axis in range(3)
    ])

    rotations = Slerp(gt_ts, gt_rotations)(timestamps).as_matrix()

    return positions, rotations


def main():
    print("Loading ground truth...")
    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    print("Loading SuperPoint map...")
    map_names, map_centers, map_rotations_wc = load_map_poses(MAP)

    map_indices = np.array([frame_index(n) for n in map_names])

    map_gt_positions, _ = interpolate_gt(
        map_indices, rgb_ts, gt_ts, gt_positions, gt_rotations
    )

    print("Fitting map-to-GT Sim(3)...")
    scale, R_align, translation = umeyama_alignment(
        map_centers, map_gt_positions
    )

    aligned_map_centers = (
        scale * (R_align @ map_centers.T)
    ).T + translation

    map_position_errors = np.linalg.norm(
        aligned_map_centers - map_gt_positions, axis=1
    )

    aligned_map_rotations = np.einsum(
        "ij,njk->nik", R_align, map_rotations_wc
    )

    map_relative_rotations = np.einsum(
        "nij,njk->nik",
        # GT rotation transpose converts world-frame orientations
        # into the relative rotation used for angular error.
        np.zeros_like(aligned_map_rotations),
        aligned_map_rotations,
    ) if False else None

    # Load localized query poses.
    query_names, query_centers, query_rotations_wc = load_query_poses(
        LOCALIZATION
    )

    if not query_names:
        raise RuntimeError("No query poses found in localization results.")

    query_indices = np.array([frame_index(n) for n in query_names])

    query_gt_positions, query_gt_rotations = interpolate_gt(
        query_indices, rgb_ts, gt_ts, gt_positions, gt_rotations
    )

    aligned_query_centers = (
        scale * (R_align @ query_centers.T)
    ).T + translation

    position_errors = np.linalg.norm(
        aligned_query_centers - query_gt_positions, axis=1
    )

    aligned_query_rotations = np.einsum(
        "ij,njk->nik", R_align, query_rotations_wc
    )

    relative_rotations = np.einsum(
        "nij,njk->nik",
        query_gt_rotations.transpose(0, 2, 1),
        aligned_query_rotations,
    )

    rotation_errors = np.degrees(
        Rotation.from_matrix(relative_rotations).magnitude()
    )

    with SUMMARY.open() as f:
        summary = {
            row["image"]: row for row in csv.DictReader(f)
        }

    rows = []

    for i, name in enumerate(query_names):
        rows.append({
            "image": name,
            "localized": summary[name]["localized"],
            "num_inliers": summary[name]["num_inliers"],
            "num_matches": summary[name]["num_matches"],
            "inlier_ratio": summary[name]["inlier_ratio"],
            "position_error_m": position_errors[i],
            "rotation_error_deg": rotation_errors[i],
        })

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 70)
    print("SUPERPOINT QUERY LOCALIZATION ACCURACY")
    print("=" * 70)
    print(f"Map images: {len(map_names)}")
    print(f"Localized queries: {len(query_names)}")
    print(f"Sim(3) scale: {scale:.9f}")

    print("\nMap alignment sanity check:")
    print(f"Position median: {np.median(map_position_errors)*1000:.3f} mm")
    print(f"Position P90: {np.percentile(map_position_errors, 90)*1000:.3f} mm")

    print("\nQuery position error:")
    print(f"Median: {np.median(position_errors)*1000:.3f} mm")
    print(f"Mean:   {np.mean(position_errors)*1000:.3f} mm")
    print(f"P90:    {np.percentile(position_errors, 90)*1000:.3f} mm")
    print(f"P95:    {np.percentile(position_errors, 95)*1000:.3f} mm")
    print(f"Max:    {np.max(position_errors)*1000:.3f} mm")

    print("\nQuery rotation error:")
    print(f"Median: {np.median(rotation_errors):.3f} deg")
    print(f"Mean:   {np.mean(rotation_errors):.3f} deg")
    print(f"P90:    {np.percentile(rotation_errors, 90):.3f} deg")
    print(f"P95:    {np.percentile(rotation_errors, 95):.3f} deg")
    print(f"Max:    {np.max(rotation_errors):.3f} deg")

    print(f"\nPer-query results: {OUTPUT}")


if __name__ == "__main__":
    main()
