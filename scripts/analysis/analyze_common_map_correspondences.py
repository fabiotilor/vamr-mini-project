#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import pycolmap
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
OUTPUT = DATA / "hloc/full_coverage_no_query"

LOG_PATH = OUTPUT / "localization_results.txt_logs.pkl"
ERROR_PATH = OUTPUT / "common_map_comparison.csv"
MAP_PATH = DATA / "reconstruction_superpoint_common"

OUT_PATH = OUTPUT / "correspondence_diagnostics.csv"

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
GRID_SIZE = 4


def frame_index(name):
    try:
        return int(Path(name).stem.split("_")[-1])
    except (ValueError, IndexError):
        return None


def get_support_data(cluster, inlier_mask):
    """
    Extract query keypoint indices and supporting database images
    from HLoc's keypoint_index_to_db structure.
    """
    mapping = cluster["keypoint_index_to_db"]

    if not isinstance(mapping, tuple) or len(mapping) != 2:
        raise RuntimeError(
            "Unexpected keypoint_index_to_db structure: "
            f"{type(mapping)}"
        )

    query_keypoint_indices, support_mapping = mapping

    query_keypoint_indices = np.asarray(
        query_keypoint_indices
    )

    if len(query_keypoint_indices) != len(inlier_mask):
        raise RuntimeError(
            "Keypoint index / inlier mask length mismatch: "
            f"{len(query_keypoint_indices)} vs {len(inlier_mask)}"
        )

    inlier_query_indices = query_keypoint_indices[inlier_mask]

    supporting_db_positions = set()
    refs_per_inlier = []

    for i in np.flatnonzero(inlier_mask):
        entry = support_mapping[i]

        # Expected structure: (point3D_id, [database positions])
        if isinstance(entry, tuple) and len(entry) == 2:
            db_positions = entry[1]
        else:
            raise RuntimeError(
                f"Unexpected support entry at index {i}: {entry}"
            )

        db_positions = list(db_positions)
        refs_per_inlier.append(len(db_positions))
        supporting_db_positions.update(db_positions)

    return (
        inlier_query_indices,
        supporting_db_positions,
        refs_per_inlier,
    )


def spatial_metrics(points):
    points = np.asarray(points, dtype=float)

    if len(points) == 0:
        return {
            "grid_cells": 0,
            "bbox_area_fraction": np.nan,
            "linearity": np.nan,
        }

    x = points[:, 0]
    y = points[:, 1]

    gx = np.clip(
        (x / IMAGE_WIDTH * GRID_SIZE).astype(int),
        0,
        GRID_SIZE - 1,
    )
    gy = np.clip(
        (y / IMAGE_HEIGHT * GRID_SIZE).astype(int),
        0,
        GRID_SIZE - 1,
    )

    occupied_cells = len(set(zip(gx, gy)))

    bbox_width = max(float(x.max() - x.min()), 0.0)
    bbox_height = max(float(y.max() - y.min()), 0.0)

    bbox_fraction = (
        bbox_width * bbox_height
        / (IMAGE_WIDTH * IMAGE_HEIGHT)
    )

    if len(points) < 3:
        linearity = np.nan
    else:
        centered = points - points.mean(axis=0)
        eigenvalues = np.linalg.eigvalsh(
            np.cov(centered.T)
        )
        eigenvalues = np.sort(
            np.maximum(eigenvalues, 0)
        )[::-1]

        if eigenvalues[0] > 1e-12:
            linearity = (
                eigenvalues[0] - eigenvalues[1]
            ) / eigenvalues[0]
        else:
            linearity = np.nan

    return {
        "grid_cells": occupied_cells,
        "bbox_area_fraction": bbox_fraction,
        "linearity": linearity,
    }


def find_best_cluster(query_log):
    clusters = query_log.get("log_clusters", [])

    candidates = []

    for cluster in clusters:
        pnp = cluster.get("PnP_ret")

        if pnp is None:
            continue

        if not isinstance(pnp, dict):
            continue

        if "inlier_mask" not in pnp:
            continue

        candidates.append(cluster)

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda c: int(c["PnP_ret"].get("num_inliers", 0)),
    )


# ------------------------------------------------------------
# Load logs and map
# ------------------------------------------------------------

print("=" * 75)
print("LOADING COMMON-MAP LOCALIZATION LOGS")
print("=" * 75)

with LOG_PATH.open("rb") as f:
    logs = pickle.load(f)

loc_logs = logs["loc"]

rec = pycolmap.Reconstruction(str(MAP_PATH))

image_id_to_name = {
    image.image_id: image.name
    for image in rec.images.values()
}

error_by_name = {}

with ERROR_PATH.open() as f:
    for row in csv.DictReader(f):
        error_by_name[row["image"]] = row

print(f"Queries in localization logs: {len(loc_logs)}")
print(f"Map images: {len(image_id_to_name)}")


# ------------------------------------------------------------
# Per-query diagnostics
# ------------------------------------------------------------

rows = []

for query_name, query_log in loc_logs.items():
    if query_name not in error_by_name:
        continue

    cluster = find_best_cluster(query_log)

    if cluster is None:
        print(f"WARNING: no valid PnP cluster for {query_name}")
        continue

    pnp = cluster["PnP_ret"]

    inlier_mask = np.asarray(
        pnp["inlier_mask"],
        dtype=bool,
    )

    points3D_ids = np.asarray(
        cluster["points3D_ids"]
    )

    keypoints_query = np.asarray(
        cluster["keypoints_query"]
    )

    if len(points3D_ids) != len(inlier_mask):
        raise RuntimeError(
            f"{query_name}: points3D_ids and mask differ in length"
        )

    if len(keypoints_query) != len(inlier_mask):
        raise RuntimeError(
            f"{query_name}: keypoints_query and mask differ in length"
        )

    inlier_count = int(inlier_mask.sum())

    if inlier_count == 0:
        continue

    inlier_3d_ids = points3D_ids[inlier_mask]
    inlier_xy = keypoints_query[inlier_mask]

    (
        inlier_query_indices,
        supporting_db_positions,
        refs_per_inlier,
    ) = get_support_data(cluster, inlier_mask)

    unique_2d = len(np.unique(inlier_query_indices))
    unique_3d = len(np.unique(inlier_3d_ids))

    db_images = cluster["db"]

    supporting_names = set()

    for position in supporting_db_positions:
        db_image = db_images[position]

        if isinstance(db_image, (int, np.integer)):
            name = image_id_to_name.get(int(db_image))
        else:
            name = str(db_image)

        if name is not None:
            supporting_names.add(name)

    query_frame = frame_index(query_name)

    reference_distances = []

    for name in supporting_names:
        ref_frame = frame_index(name)

        if ref_frame is not None and query_frame is not None:
            reference_distances.append(
                abs(query_frame - ref_frame)
            )

    spatial = spatial_metrics(inlier_xy)

    error_row = error_by_name[query_name]

    position_error = float(
        error_row["common_position_error_mm"]
    )

    rotation_error = float(
        error_row["common_rotation_error_deg"]
    )

    num_matches = len(inlier_mask)

    rows.append({
        "image": query_name,
        "frame": query_frame,
        "position_error_mm": position_error,
        "rotation_error_deg": rotation_error,
        "num_matches": num_matches,
        "num_inliers": inlier_count,
        "inlier_ratio": inlier_count / num_matches,
        "unique_2d_inliers": unique_2d,
        "unique_3d_inliers": unique_3d,
        "supporting_reference_images": len(supporting_names),
        "mean_references_per_inlier": float(
            np.mean(refs_per_inlier)
        ),
        "median_reference_frame_distance": (
            float(np.median(reference_distances))
            if reference_distances else np.nan
        ),
        "nearest_reference_frame_distance": (
            float(np.min(reference_distances))
            if reference_distances else np.nan
        ),
        **spatial,
    })


rows.sort(key=lambda row: row["frame"])

if not rows:
    raise RuntimeError("No valid query diagnostics were extracted.")


# ------------------------------------------------------------
# Save CSV
# ------------------------------------------------------------

with OUT_PATH.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(rows)


# ------------------------------------------------------------
# Print per-query results
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PER-QUERY CORRESPONDENCE DIAGNOSTICS")
print("=" * 75)

print(
    f"{'Frame':>6} {'Error':>8} {'Inliers':>8} "
    f"{'Unique2D':>9} {'Unique3D':>9} "
    f"{'Refs':>6} {'Grid':>6} {'BBox':>7} "
    f"{'RefDist':>8}"
)

for r in rows:
    print(
        f"{r['frame']:6d} "
        f"{r['position_error_mm']:8.2f} "
        f"{r['num_inliers']:8d} "
        f"{r['unique_2d_inliers']:9d} "
        f"{r['unique_3d_inliers']:9d} "
        f"{r['supporting_reference_images']:6d} "
        f"{r['grid_cells']:6d} "
        f"{r['bbox_area_fraction']:7.3f} "
        f"{r['median_reference_frame_distance']:8.1f}"
    )


# ------------------------------------------------------------
# Correlations
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("SPEARMAN CORRELATIONS WITH POSITION ERROR")
print("=" * 75)


def correlate(label, key, subset):
    x = np.array(
        [r[key] for r in subset],
        dtype=float,
    )
    y = np.array(
        [r["position_error_mm"] for r in subset],
        dtype=float,
    )

    valid = np.isfinite(x) & np.isfinite(y)

    if valid.sum() < 4 or np.std(x[valid]) < 1e-12:
        print(f"{label:38s} insufficient variation")
        return

    rho, p = spearmanr(x[valid], y[valid])

    print(
        f"{label:38s} "
        f"rho={rho:+.3f}  p={p:.4f}  n={valid.sum()}"
    )


metrics = [
    ("Inlier count", "num_inliers"),
    ("Unique 2D inliers", "unique_2d_inliers"),
    ("Unique 3D inliers", "unique_3d_inliers"),
    ("Supporting reference images", "supporting_reference_images"),
    ("Mean references per inlier", "mean_references_per_inlier"),
    ("Median reference frame distance", "median_reference_frame_distance"),
    ("Nearest reference frame distance", "nearest_reference_frame_distance"),
    ("Occupied image grid cells", "grid_cells"),
    ("Inlier bounding-box fraction", "bbox_area_fraction"),
    ("Inlier spatial linearity", "linearity"),
]

for label, key in metrics:
    correlate(label, key, rows)


# ------------------------------------------------------------
# Region-specific results
# ------------------------------------------------------------

regions = {
    "control": [r for r in rows if 500 <= r["frame"] <= 530],
    "before_gap": [r for r in rows if 1440 <= r["frame"] <= 1470],
    "after_gap": [r for r in rows if 1615 <= r["frame"] <= 1650],
}

for region_name, subset in regions.items():
    print(f"\n{region_name.upper()} (n={len(subset)})")

    for label, key in metrics:
        correlate(label, key, subset)


print("\n" + "=" * 75)
print(f"Saved: {OUT_PATH}")
print("Diagnostic completed.")
