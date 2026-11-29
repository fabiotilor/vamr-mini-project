#!/usr/bin/env python3

import csv
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
HLOC_DIR = DATA / "hloc"

sys.path.insert(0, str(ROOT / "hloc"))

from hloc import reconstruction, localize_sfm
import run_leaveout_localization as runner


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

IMAGE_DIR = DATA / "colmap_images"

FEATURES = HLOC_DIR / "map_superpoint.h5"
MATCHES = HLOC_DIR / "map_matches_superpoint_lightglue.h5"
ORIGINAL_PAIRS = HLOC_DIR / "map_pairs_netvlad.txt"

CALIBRATION_MODEL = DATA / "reconstruction/calibrated/sparse/1"
FULL_MAP_DIR = DATA / "reconstruction_superpoint"

NEW_MAP_DIR = DATA / "reconstruction_superpoint_common"
OUTPUT_DIR = HLOC_DIR / "full_coverage_no_query"

RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

EXPERIMENTS = ["before_gap", "after_gap", "control"]

RANSAC_THRESHOLD = 12.0

EXCLUDED_INDICES = [
    1440, 1445, 1450, 1455, 1460, 1465, 1470,
    1615, 1620, 1625, 1630, 1635, 1640, 1645, 1650,
    500, 505, 510, 515, 520, 525, 530,
]

EXCLUDED_NAMES = {
    f"frame_{i:010d}.png"
    for i in EXCLUDED_INDICES
}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def read_pairs(path):
    pairs = []

    for line in path.read_text().splitlines():
        fields = line.split()

        if len(fields) < 2:
            continue

        pairs.append((fields[0], fields[1]))

    return pairs


def write_pairs(pairs, path):
    with path.open("w") as f:
        for query, reference in pairs:
            f.write(f"{query} {reference}\n")


def load_reconstruction_poses(path):
    reconstruction_obj = pycolmap.Reconstruction(str(path))

    poses = {}

    for image in reconstruction_obj.images.values():
        pose = image.cam_from_world()

        R_cw = pose.rotation.matrix()
        t_cw = np.asarray(pose.translation)

        center = -R_cw.T @ t_cw
        R_wc = R_cw.T

        poses[image.name] = {
            "center": center,
            "rotation_wc": R_wc,
        }

    return poses, reconstruction_obj


def pose_errors(
    estimated_center,
    estimated_rotation_wc,
    gt_center,
    gt_rotation_wc,
):
    position_error_mm = (
        np.linalg.norm(estimated_center - gt_center) * 1000.0
    )

    relative = gt_rotation_wc.T @ estimated_rotation_wc

    rotation_error_deg = np.degrees(
        Rotation.from_matrix(relative).magnitude()
    )

    return float(position_error_mm), float(rotation_error_deg)


def print_statistics(label, values, unit):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        print(f"{label}: no valid values")
        return

    print(f"{label}:")
    print(f"  Count:  {len(values)}")
    print(f"  Median: {np.median(values):.3f} {unit}")
    print(f"  Mean:   {np.mean(values):.3f} {unit}")
    print(f"  P90:    {np.percentile(values, 90):.3f} {unit}")
    print(f"  P95:    {np.percentile(values, 95):.3f} {unit}")
    print(f"  Max:    {np.max(values):.3f} {unit}")


# ------------------------------------------------------------
# 1. Validate paths and prevent overwriting
# ------------------------------------------------------------

required = [
    IMAGE_DIR,
    FEATURES,
    MATCHES,
    ORIGINAL_PAIRS,
    CALIBRATION_MODEL,
    FULL_MAP_DIR,
    RGB_TIMESTAMPS,
    GROUND_TRUTH,
]

for path in required:
    if not path.exists():
        raise FileNotFoundError(path)

if NEW_MAP_DIR.exists():
    raise FileExistsError(
        f"New map output already exists: {NEW_MAP_DIR}\n"
        "Inspect or move it before rerunning."
    )

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Experiment output already exists: {OUTPUT_DIR}\n"
        "Inspect or move it before rerunning."
    )

OUTPUT_DIR.mkdir(parents=True)


# ------------------------------------------------------------
# 2. Load the feature image list and define retained images
# ------------------------------------------------------------

print("=" * 75)
print("PREPARING COMMON-COVERAGE EXPERIMENT")
print("=" * 75)

with h5py.File(FEATURES, "r") as f:
    all_images = sorted(f.keys())

if len(all_images) != 315:
    raise RuntimeError(
        f"Expected 315 feature images, found {len(all_images)}"
    )

missing_exclusions = EXCLUDED_NAMES - set(all_images)

if missing_exclusions:
    raise RuntimeError(
        f"Excluded images missing from feature database: "
        f"{sorted(missing_exclusions)}"
    )

retained_names = [
    name for name in all_images
    if name not in EXCLUDED_NAMES
]

if len(retained_names) != 293:
    raise RuntimeError(
        f"Expected 293 retained images, got {len(retained_names)}"
    )

missing_files = [
    name for name in retained_names
    if not (IMAGE_DIR / name).is_file()
]

if missing_files:
    raise RuntimeError(
        f"Missing retained image files: {missing_files[:10]}"
    )

retained_set = set(retained_names)

print(f"Original images: {len(all_images)}")
print(f"Excluded query images: {len(EXCLUDED_NAMES)}")
print(f"Retained reference images: {len(retained_names)}")


# ------------------------------------------------------------
# 3. Create the map reconstruction retrieval file
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("FILTERING MAP RETRIEVAL PAIRS")
print("=" * 75)

original_map_pairs = read_pairs(ORIGINAL_PAIRS)

map_pairs = [
    (query, reference)
    for query, reference in original_map_pairs
    if query in retained_set and reference in retained_set
]

if not map_pairs:
    raise RuntimeError("No map retrieval pairs remain.")

map_pairs_path = OUTPUT_DIR / "map_pairs_filtered.txt"
write_pairs(map_pairs, map_pairs_path)

map_query_counts = defaultdict(int)

for query, reference in map_pairs:
    map_query_counts[query] += 1

missing_map_queries = retained_set - set(map_query_counts)

if missing_map_queries:
    raise RuntimeError(
        "Some retained images have no outgoing map retrieval pairs: "
        f"{sorted(missing_map_queries)[:20]}"
    )

print(f"Original map pairs: {len(original_map_pairs)}")
print(f"Filtered map pairs: {len(map_pairs)}")
print(
    "Pairs per retained image: "
    f"min={min(map_query_counts.values())}, "
    f"median={np.median(list(map_query_counts.values())):.1f}, "
    f"max={max(map_query_counts.values())}"
)


# ------------------------------------------------------------
# 4. Create the 22 held-out query list
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PREPARING HELD-OUT QUERIES")
print("=" * 75)

query_names = sorted(
    EXCLUDED_NAMES,
    key=runner.frame_index,
)

if len(query_names) != 22:
    raise RuntimeError("Expected exactly 22 held-out queries.")

query_file = OUTPUT_DIR / "queries_with_intrinsics.txt"

runner.create_query_file(
    query_names,
    query_file,
)

print(f"Query images: {len(query_names)}")
print(f"Query file: {query_file}")


# ------------------------------------------------------------
# 5. Create query retrieval pairs
#
# Use the original top-20 NetVLAD rankings.
# Remove every reference excluded from the map.
# Preserve original ranking order.
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("FILTERING QUERY RETRIEVAL PAIRS")
print("=" * 75)

original_query_pairs = read_pairs(ORIGINAL_PAIRS)

query_set = set(query_names)

query_pairs = []
seen = set()

for query, reference in original_query_pairs:
    if query not in query_set:
        continue

    if reference not in retained_set:
        continue

    pair = (query, reference)

    if pair in seen:
        continue

    seen.add(pair)
    query_pairs.append(pair)

query_pair_counts = defaultdict(int)

for query, reference in query_pairs:
    query_pair_counts[query] += 1

missing_queries = [
    name for name in query_names
    if query_pair_counts[name] == 0
]

if missing_queries:
    raise RuntimeError(
        f"Queries without retained references: {missing_queries}"
    )

query_pairs_path = OUTPUT_DIR / "query_pairs_filtered.txt"
write_pairs(query_pairs, query_pairs_path)

print(f"Original query pairs: {len(query_names) * 20}")
print(f"Filtered unique query pairs: {len(query_pairs)}")

for name in query_names:
    print(
        f"  {name}: {query_pair_counts[name]} references"
    )


# ------------------------------------------------------------
# 6. Validate all required LightGlue matches
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("VALIDATING LIGHTGLUE MATCHES")
print("=" * 75)

from hloc.utils.parsers import names_to_pair

with h5py.File(MATCHES, "r") as f:
    available_pairs = set()

    for first in f.keys():
        group = f[first]

        if not isinstance(group, h5py.Group):
            continue

        for second in group.keys():
            available_pairs.add(names_to_pair(first, second))

missing_matches = []

for query, reference in map_pairs + query_pairs:
    key = names_to_pair(query, reference)
    reverse_key = names_to_pair(reference, query)

    if key not in available_pairs and reverse_key not in available_pairs:
        missing_matches.append((query, reference))

if missing_matches:
    raise RuntimeError(
        f"Missing {len(missing_matches)} LightGlue pairs. "
        f"Examples: {missing_matches[:10]}"
    )

print(
    f"All {len(map_pairs) + len(query_pairs)} "
    "map and query pairs have LightGlue matches."
)


# ------------------------------------------------------------
# 7. Load original fixed calibration
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("LOADING CAMERA CALIBRATION")
print("=" * 75)

calibration = pycolmap.Reconstruction(str(CALIBRATION_MODEL))

if len(calibration.cameras) != 1:
    raise RuntimeError("Expected exactly one calibration camera.")

original_camera = next(iter(calibration.cameras.values()))

if original_camera.model_name != "OPENCV":
    raise RuntimeError(
        f"Expected OPENCV, got {original_camera.model_name}"
    )

if (original_camera.width, original_camera.height) != (640, 480):
    raise RuntimeError("Unexpected image resolution.")

camera_params = ",".join(
    f"{x:.12g}" for x in original_camera.params
)

print(f"Camera: {original_camera.model_name}")
print(f"Resolution: {original_camera.width} x {original_camera.height}")
print(f"Parameters: {original_camera.params}")


# ------------------------------------------------------------
# 8. Build the 293-image reconstruction
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("BUILDING COMMON-COVERAGE RECONSTRUCTION")
print("=" * 75)

image_options = {
    "camera_model": "OPENCV",
    "camera_params": camera_params,
}

mapper_options = {
    "num_threads": 8,
    "min_num_matches": 15,
    "ba_refine_focal_length": False,
    "ba_refine_principal_point": False,
    "ba_refine_extra_params": False,
    "multiple_models": False,
    "max_num_models": 1,
}

NEW_MAP_DIR.mkdir(parents=True)

print(f"Map output: {NEW_MAP_DIR}")
print(f"Reference images: {len(retained_names)}")
print(f"Map retrieval pairs: {len(map_pairs)}")
print("Camera mode: SINGLE")
print("Camera calibration: fixed")

new_map = reconstruction.main(
    sfm_dir=NEW_MAP_DIR,
    image_dir=IMAGE_DIR,
    pairs=map_pairs_path,
    features=FEATURES,
    matches=MATCHES,
    camera_mode=pycolmap.CameraMode.SINGLE,
    verbose=True,
    image_list=retained_names,
    image_options=image_options,
    mapper_options=mapper_options,
)

if new_map is None:
    raise RuntimeError("COLMAP failed to produce the new reconstruction.")

print("\nNew reconstruction:")
print(f"  Registered images: {new_map.num_reg_images()}")
print(f"  3D points: {new_map.num_points3D()}")
print(f"  Cameras: {len(new_map.cameras)}")

if new_map.num_reg_images() < 250:
    raise RuntimeError(
        "Unexpectedly few registered images. "
        "Inspect the reconstruction before continuing."
    )


# ------------------------------------------------------------
# 9. Run HLoc localization
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("RUNNING HLOC LOCALIZATION")
print("=" * 75)

results_path = OUTPUT_DIR / "localization_results.txt"
logs_path = Path(str(results_path) + "_logs.pkl")
summary_path = OUTPUT_DIR / "localization_summary.csv"

print(f"Queries: {len(query_names)}")
print(f"RANSAC threshold: {RANSAC_THRESHOLD}px")

localize_sfm.main(
    NEW_MAP_DIR,
    query_file,
    query_pairs_path,
    FEATURES,
    MATCHES,
    results_path,
    ransac_thresh=RANSAC_THRESHOLD,
    covisibility_clustering=True,
)

if not logs_path.exists():
    raise RuntimeError(
        f"HLoc did not create its expected log file: {logs_path}"
    )

with logs_path.open("rb") as f:
    logs = pickle.load(f)

summary_rows = runner.create_summary(
    logs,
    query_names,
    summary_path,
)

successes = sum(row["localized"] for row in summary_rows)

print("\nLocalization summary:")
print(f"  Queries: {len(query_names)}")
print(f"  Successful PnP: {successes}/{len(query_names)}")


# ------------------------------------------------------------
# 10. Align new map to original full map
#
# This alignment uses the 293 shared reference camera centres.
# No held-out query poses are used.
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("ALIGNING NEW MAP TO ORIGINAL FULL MAP")
print("=" * 75)

new_poses, new_reconstruction = load_reconstruction_poses(
    NEW_MAP_DIR
)

full_poses, full_reconstruction = load_reconstruction_poses(
    FULL_MAP_DIR
)

shared_names = sorted(
    set(new_poses) & set(full_poses)
)

if len(shared_names) < 100:
    raise RuntimeError(
        f"Too few shared cameras for alignment: {len(shared_names)}"
    )

new_shared_centers = np.array([
    new_poses[name]["center"]
    for name in shared_names
])

full_shared_centers = np.array([
    full_poses[name]["center"]
    for name in shared_names
])

scale_new_to_full, R_new_to_full, t_new_to_full = (
    runner.umeyama_alignment(
        new_shared_centers,
        full_shared_centers,
    )
)

aligned_new_centers = (
    scale_new_to_full
    * (R_new_to_full @ new_shared_centers.T)
).T + t_new_to_full

shared_residuals_mm = (
    np.linalg.norm(
        aligned_new_centers - full_shared_centers,
        axis=1,
    ) * 1000.0
)

print(f"New map registered images: {len(new_poses)}")
print(f"Original full map images: {len(full_poses)}")
print(f"Shared registered cameras: {len(shared_names)}")
print(f"New-to-full scale: {scale_new_to_full:.9f}")
print(
    "New-to-full rotation angle: "
    f"{np.degrees(Rotation.from_matrix(R_new_to_full).magnitude()):.6f} deg"
)

print_statistics(
    "Shared camera alignment residual",
    shared_residuals_mm,
    "mm",
)


# ------------------------------------------------------------
# 11. Fit original full map to ground truth
#
# This is the same full-map alignment used for the earlier
# full-map evaluation. Only full-map reference camera centres
# participate in the alignment.
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("LOADING FULL-MAP GROUND-TRUTH ALIGNMENT")
print("=" * 75)

rgb_ts = np.loadtxt(
    RGB_TIMESTAMPS,
    dtype=np.int64,
) / 1e6

gt = np.loadtxt(
    GROUND_TRUTH,
    comments="#",
)

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

full_map_names = sorted(full_poses)

full_map_indices = np.array([
    runner.frame_index(name)
    for name in full_map_names
])

full_map_centers = np.array([
    full_poses[name]["center"]
    for name in full_map_names
])

full_map_gt_positions, _ = runner.interpolate_gt(
    full_map_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale_full_to_gt, R_full_to_gt, t_full_to_gt = (
    runner.umeyama_alignment(
        full_map_centers,
        full_map_gt_positions,
    )
)

aligned_full_centers = (
    scale_full_to_gt
    * (R_full_to_gt @ full_map_centers.T)
).T + t_full_to_gt

full_map_alignment_errors_mm = (
    np.linalg.norm(
        aligned_full_centers - full_map_gt_positions,
        axis=1,
    ) * 1000.0
)

print(f"Full-map-to-GT scale: {scale_full_to_gt:.9f}")

print_statistics(
    "Original full-map alignment residual",
    full_map_alignment_errors_mm,
    "mm",
)


# ------------------------------------------------------------
# 12. Evaluate query poses in the common full-map frame
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("EVALUATING QUERY POSES")
print("=" * 75)

query_poses = runner.load_query_poses(results_path)

query_indices = np.array([
    runner.frame_index(name)
    for name in query_names
])

query_gt_positions, query_gt_rotations = runner.interpolate_gt(
    query_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

summary_by_name = {
    row["image"]: row
    for row in summary_rows
}

rows = []

for i, name in enumerate(query_names):
    summary = summary_by_name[name]
    pose = query_poses.get(name)

    position_error_mm = float("nan")
    rotation_error_deg = float("nan")

    if pose is not None and summary["localized"]:
        # Query camera centre from new-map coordinates.
        center_new = pose["center"]

        # New map -> original full-map coordinate frame.
        center_full = (
            scale_new_to_full
            * (R_new_to_full @ center_new)
            + t_new_to_full
        )

        # Original full-map frame -> GT frame.
        center_gt_estimated = (
            scale_full_to_gt
            * (R_full_to_gt @ center_full)
            + t_full_to_gt
        )

        # Rotations are world-from-camera.
        rotation_wc_new = pose["rotation_wc"]

        rotation_wc_full = (
            R_new_to_full @ rotation_wc_new
        )

        rotation_wc_gt = (
            R_full_to_gt @ rotation_wc_full
        )

        position_error_mm, rotation_error_deg = pose_errors(
            center_gt_estimated,
            rotation_wc_gt,
            query_gt_positions[i],
            query_gt_rotations[i].as_matrix(),
        )

    rows.append({
        "image": name,
        "localized": bool(summary["localized"]),
        "num_inliers": summary["num_inliers"],
        "num_matches": summary["num_matches"],
        "inlier_ratio": summary["inlier_ratio"],
        "common_position_error_mm": position_error_mm,
        "common_rotation_error_deg": rotation_error_deg,
    })


# ------------------------------------------------------------
# 13. Compare against previous leave-out experiments
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("COMPARING AGAINST LEAVE-OUT EXPERIMENTS")
print("=" * 75)

previous_results = {}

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
            previous_results[row["image"]] = {
                "position_error_mm": float(row["position_error_mm"]),
                "rotation_error_deg": float(row["rotation_error_deg"]),
            }

comparison_rows = []

for row in rows:
    previous = previous_results.get(row["image"], {})

    old_position = previous.get(
        "position_error_mm",
        float("nan"),
    )

    old_rotation = previous.get(
        "rotation_error_deg",
        float("nan"),
    )

    new_position = row["common_position_error_mm"]
    new_rotation = row["common_rotation_error_deg"]

    comparison_rows.append({
        **row,
        "leaveout_position_error_mm": old_position,
        "position_error_change_mm": (
            new_position - old_position
            if math.isfinite(new_position)
            and math.isfinite(old_position)
            else float("nan")
        ),
        "leaveout_rotation_error_deg": old_rotation,
        "rotation_error_change_deg": (
            new_rotation - old_rotation
            if math.isfinite(new_rotation)
            and math.isfinite(old_rotation)
            else float("nan")
        ),
    })

comparison_path = OUTPUT_DIR / "common_map_comparison.csv"

with comparison_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=comparison_rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(comparison_rows)


# ------------------------------------------------------------
# 14. Save and report
# ------------------------------------------------------------

successful = [
    row for row in rows
    if row["localized"]
    and math.isfinite(row["common_position_error_mm"])
    and math.isfinite(row["common_rotation_error_deg"])
]

position_errors = [
    row["common_position_error_mm"]
    for row in successful
]

rotation_errors = [
    row["common_rotation_error_deg"]
    for row in successful
]

print("\n" + "=" * 75)
print("FINAL COMMON-MAP RESULTS")
print("=" * 75)

print(f"Queries: {len(rows)}")
print(f"Successful PnP: {len(successful)}/{len(rows)}")

print_statistics(
    "Position error",
    position_errors,
    "mm",
)

print_statistics(
    "Rotation error",
    rotation_errors,
    "deg",
)

print("\nPer-query comparison:")

print(
    f"{'Frame':>6} "
    f"{'Old mm':>10} "
    f"{'New mm':>10} "
    f"{'Change':>10} "
    f"{'Old deg':>10} "
    f"{'New deg':>10}"
)

for row in comparison_rows:
    frame = runner.frame_index(row["image"])

    old_pos = row["leaveout_position_error_mm"]
    new_pos = row["common_position_error_mm"]
    change = row["position_error_change_mm"]

    old_rot = row["leaveout_rotation_error_deg"]
    new_rot = row["common_rotation_error_deg"]

    print(
        f"{frame:6d} "
        f"{old_pos:10.2f} "
        f"{new_pos:10.2f} "
        f"{change:10.2f} "
        f"{old_rot:10.3f} "
        f"{new_rot:10.3f}"
    )

print("\nOutput files:")
print(f"  New reconstruction: {NEW_MAP_DIR}")
print(f"  Query retrieval:    {query_pairs_path}")
print(f"  Query poses:        {results_path}")
print(f"  HLoc logs:          {logs_path}")
print(f"  Summary:            {summary_path}")
print(f"  Comparison CSV:     {comparison_path}")

print("\nExperiment completed.")
