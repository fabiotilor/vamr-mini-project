#!/usr/bin/env python3

import csv
import math
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

import run_leaveout_localization as runner


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
HLOC_DIR = DATA / "hloc"

NEW_MAP_DIR = DATA / "reconstruction_superpoint_common"
FULL_MAP_DIR = DATA / "reconstruction_superpoint"
OUTPUT_DIR = HLOC_DIR / "full_coverage_no_query"

RESULTS = OUTPUT_DIR / "localization_results.txt"
SUMMARY = OUTPUT_DIR / "localization_summary.csv"

RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

EXPERIMENTS = ["before_gap", "after_gap", "control"]

EXCLUDED_INDICES = [
    1440, 1445, 1450, 1455, 1460, 1465, 1470,
    1615, 1620, 1625, 1630, 1635, 1640, 1645, 1650,
    500, 505, 510, 515, 520, 525, 530,
]

QUERY_NAMES = sorted(
    [f"frame_{i:010d}.png" for i in EXCLUDED_INDICES],
    key=runner.frame_index,
)


def load_poses(path):
    rec = pycolmap.Reconstruction(str(path))
    poses = {}

    for image in rec.images.values():
        pose = image.cam_from_world()
        R_cw = pose.rotation.matrix()
        t_cw = np.asarray(pose.translation)

        poses[image.name] = {
            "center": -R_cw.T @ t_cw,
            "rotation_wc": R_cw.T,
        }

    return poses, rec


def print_stats(label, values, unit):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    print(f"\n{label}:")
    print(f"  Count:  {len(values)}")
    print(f"  Median: {np.median(values):.3f} {unit}")
    print(f"  Mean:   {np.mean(values):.3f} {unit}")
    print(f"  P90:    {np.percentile(values, 90):.3f} {unit}")
    print(f"  P95:    {np.percentile(values, 95):.3f} {unit}")
    print(f"  Max:    {np.max(values):.3f} {unit}")


# ------------------------------------------------------------
# Validate existing outputs
# ------------------------------------------------------------

for path in [
    NEW_MAP_DIR / "cameras.bin",
    NEW_MAP_DIR / "images.bin",
    NEW_MAP_DIR / "points3D.bin",
    FULL_MAP_DIR / "cameras.bin",
    FULL_MAP_DIR / "images.bin",
    FULL_MAP_DIR / "points3D.bin",
    RESULTS,
    SUMMARY,
    RGB_TIMESTAMPS,
    GROUND_TRUTH,
]:
    if not path.exists():
        raise FileNotFoundError(path)


# ------------------------------------------------------------
# Load map poses
# ------------------------------------------------------------

print("=" * 75)
print("ALIGNING NEW MAP TO ORIGINAL FULL MAP")
print("=" * 75)

new_poses, new_rec = load_poses(NEW_MAP_DIR)
full_poses, full_rec = load_poses(FULL_MAP_DIR)

shared_names = sorted(set(new_poses) & set(full_poses))

if len(shared_names) < 100:
    raise RuntimeError(
        f"Too few shared cameras: {len(shared_names)}"
    )

new_centers = np.array([
    new_poses[name]["center"] for name in shared_names
])

full_centers = np.array([
    full_poses[name]["center"] for name in shared_names
])

scale_new_full, R_new_full, t_new_full = (
    runner.umeyama_alignment(new_centers, full_centers)
)

aligned_new_centers = (
    scale_new_full * (R_new_full @ new_centers.T)
).T + t_new_full

shared_errors_mm = (
    np.linalg.norm(aligned_new_centers - full_centers, axis=1)
    * 1000.0
)

print(f"New map registered images: {len(new_poses)}")
print(f"Full map registered images: {len(full_poses)}")
print(f"Shared cameras: {len(shared_names)}")
print(f"New-to-full scale: {scale_new_full:.9f}")
print(
    "New-to-full coordinate rotation angle: "
    f"{np.degrees(Rotation.from_matrix(R_new_full).magnitude()):.6f} deg"
)

print_stats(
    "Shared camera alignment residual",
    shared_errors_mm,
    "mm",
)


# ------------------------------------------------------------
# Fit original full map to GT
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("FITTING ORIGINAL FULL MAP TO GROUND TRUTH")
print("=" * 75)

rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6

gt = np.loadtxt(GROUND_TRUTH, comments="#")
gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

full_names = shared_names

full_indices = np.array([
    runner.frame_index(name) for name in full_names
])

full_centers_all = np.array([
    full_poses[name]["center"] for name in full_names
])

full_gt_positions, _ = runner.interpolate_gt(
    full_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale_full_gt, R_full_gt, t_full_gt = (
    runner.umeyama_alignment(
        full_centers_all,
        full_gt_positions,
    )
)

aligned_full_centers = (
    scale_full_gt * (R_full_gt @ full_centers_all.T)
).T + t_full_gt

full_alignment_errors_mm = (
    np.linalg.norm(
        aligned_full_centers - full_gt_positions,
        axis=1,
    ) * 1000.0
)

print(f"Full-map-to-GT scale: {scale_full_gt:.9f}")

print_stats(
    "Original full-map alignment residual",
    full_alignment_errors_mm,
    "mm",
)


# ------------------------------------------------------------
# Load saved localization and GT query poses
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("EVALUATING SAVED LOCALIZATION RESULTS")
print("=" * 75)

query_poses = runner.load_query_poses(RESULTS)

with SUMMARY.open() as f:
    summary_rows = list(csv.DictReader(f))

summary_by_name = {
    row["image"]: row for row in summary_rows
}

query_indices = np.array([
    runner.frame_index(name) for name in QUERY_NAMES
])

query_gt_positions, query_gt_rotations = runner.interpolate_gt(
    query_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

rows = []

for i, name in enumerate(QUERY_NAMES):
    summary = summary_by_name[name]
    pose = query_poses.get(name)

    localized = summary["localized"].strip().lower() in {
        "true", "1", "yes"
    }

    position_error = float("nan")
    rotation_error = float("nan")

    if pose is not None and localized:
        # New map -> original full map.
        center_full = (
            scale_new_full
            * (R_new_full @ pose["center"])
            + t_new_full
        )

        rotation_full = R_new_full @ pose["rotation_wc"]

        # Original full map -> GT frame.
        center_gt = (
            scale_full_gt
            * (R_full_gt @ center_full)
            + t_full_gt
        )

        rotation_gt = R_full_gt @ rotation_full

        position_error = (
            np.linalg.norm(center_gt - query_gt_positions[i])
            * 1000.0
        )

        # interpolate_gt returns rotation matrices, not Rotation objects.
        relative = (
            query_gt_rotations[i].T @ rotation_gt
        )

        rotation_error = np.degrees(
            Rotation.from_matrix(relative).magnitude()
        )

    rows.append({
        "image": name,
        "localized": localized,
        "num_inliers": summary["num_inliers"],
        "num_matches": summary["num_matches"],
        "inlier_ratio": summary["inlier_ratio"],
        "common_position_error_mm": position_error,
        "common_rotation_error_deg": rotation_error,
    })


# ------------------------------------------------------------
# Compare against previous leave-out results
# ------------------------------------------------------------

previous = {}

for experiment in EXPERIMENTS:
    path = (
        DATA
        / "leaveout_experiments"
        / experiment
        / "deduplicated_retrieval"
        / "localization_pose_errors.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open() as f:
        for row in csv.DictReader(f):
            previous[row["image"]] = {
                "position": float(row["position_error_mm"]),
                "rotation": float(row["rotation_error_deg"]),
            }

comparison = []

for row in rows:
    old = previous[row["image"]]

    new_pos = row["common_position_error_mm"]
    new_rot = row["common_rotation_error_deg"]

    old_pos = old["position"]
    old_rot = old["rotation"]

    comparison.append({
        **row,
        "leaveout_position_error_mm": old_pos,
        "position_error_change_mm": (
            new_pos - old_pos
            if np.isfinite(new_pos) else float("nan")
        ),
        "leaveout_rotation_error_deg": old_rot,
        "rotation_error_change_deg": (
            new_rot - old_rot
            if np.isfinite(new_rot) else float("nan")
        ),
    })

output_path = OUTPUT_DIR / "common_map_comparison.csv"

with output_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=comparison[0].keys(),
    )
    writer.writeheader()
    writer.writerows(comparison)


# ------------------------------------------------------------
# Report
# ------------------------------------------------------------

successful = [
    row for row in rows
    if row["localized"]
    and np.isfinite(row["common_position_error_mm"])
    and np.isfinite(row["common_rotation_error_deg"])
]

print("\n" + "=" * 75)
print("COMMON-MAP RESULTS")
print("=" * 75)

print(f"Queries: {len(rows)}")
print(f"Successful PnP: {len(successful)}/{len(rows)}")

print_stats(
    "Position error",
    [r["common_position_error_mm"] for r in successful],
    "mm",
)

print_stats(
    "Rotation error",
    [r["common_rotation_error_deg"] for r in successful],
    "deg",
)

print("\nPer-query comparison:")
print(
    f"{'Frame':>6} {'Old mm':>10} {'New mm':>10} "
    f"{'Change':>10} {'Old deg':>10} {'New deg':>10}"
)

for row in comparison:
    frame = runner.frame_index(row["image"])

    print(
        f"{frame:6d} "
        f"{row['leaveout_position_error_mm']:10.2f} "
        f"{row['common_position_error_mm']:10.2f} "
        f"{row['position_error_change_mm']:10.2f} "
        f"{row['leaveout_rotation_error_deg']:10.3f} "
        f"{row['common_rotation_error_deg']:10.3f}"
    )

print(f"\nSaved comparison: {output_path}")
print("\nEvaluation completed.")
