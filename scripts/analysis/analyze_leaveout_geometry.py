#!/usr/bin/env python3

import csv
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pycolmap
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
EXPERIMENT_ROOT = DATA / "leaveout_experiments"

EXPERIMENTS = ["before_gap", "after_gap", "control"]
RUN_NAME = "deduplicated_retrieval"

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
GRID_SIZE = 4


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def get_3d_points(reconstruction, point_ids):
    xyz = []

    for point_id in point_ids:
        point_id = int(point_id)

        if point_id not in reconstruction.points3D:
            raise KeyError(f"3D point {point_id} missing from reconstruction")

        xyz.append(reconstruction.points3D[point_id].xyz)

    return np.asarray(xyz, dtype=np.float64)


def image_coverage(points_2d):
    """Coverage using unique query keypoints."""

    if len(points_2d) == 0:
        return {
            "bbox_fraction": 0.0,
            "grid_cells": 0,
            "grid_fraction": 0.0,
        }

    points = np.asarray(points_2d, dtype=np.float64)

    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)

    bbox_area = (
        max(0.0, max_xy[0] - min_xy[0])
        * max(0.0, max_xy[1] - min_xy[1])
    )

    bbox_fraction = bbox_area / (IMAGE_WIDTH * IMAGE_HEIGHT)

    gx = np.floor(points[:, 0] / IMAGE_WIDTH * GRID_SIZE).astype(int)
    gy = np.floor(points[:, 1] / IMAGE_HEIGHT * GRID_SIZE).astype(int)

    gx = np.clip(gx, 0, GRID_SIZE - 1)
    gy = np.clip(gy, 0, GRID_SIZE - 1)

    occupied = set(zip(gx.tolist(), gy.tolist()))

    return {
        "bbox_fraction": float(bbox_fraction),
        "grid_cells": len(occupied),
        "grid_fraction": len(occupied) / (GRID_SIZE * GRID_SIZE),
    }


def spatial_3d(points_3d):
    """Covariance eigenvalues of unique inlier 3D points."""

    points = np.asarray(points_3d, dtype=np.float64)

    if len(points) < 3:
        return {
            "spread_x": np.nan,
            "spread_y": np.nan,
            "spread_z": np.nan,
            "linearity_ratio": np.nan,
            "planarity_ratio": np.nan,
            "smallest_eigenvalue": np.nan,
            "middle_eigenvalue": np.nan,
            "largest_eigenvalue": np.nan,
        }

    centered = points - points.mean(axis=0)
    covariance = np.cov(centered, rowvar=False)

    # Ascending order.
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)

    smallest, middle, largest = eigenvalues

    return {
        "spread_x": float(np.std(points[:, 0])),
        "spread_y": float(np.std(points[:, 1])),
        "spread_z": float(np.std(points[:, 2])),
        "linearity_ratio": (
            float(middle / largest) if largest > 0 else np.nan
        ),
        "planarity_ratio": (
            float(smallest / largest) if largest > 0 else np.nan
        ),
        "smallest_eigenvalue": float(smallest),
        "middle_eigenvalue": float(middle),
        "largest_eigenvalue": float(largest),
    }


def analyse_query(experiment, query, cluster, reconstruction, error):
    mask = np.asarray(
        cluster["PnP_ret"]["inlier_mask"],
        dtype=bool,
    )

    point_ids = np.asarray(cluster["points3D_ids"], dtype=np.int64)
    keypoint_indices, support_mapping = cluster["keypoint_index_to_db"]

    keypoint_indices = np.asarray(keypoint_indices, dtype=np.int64)
    keypoints_2d = np.asarray(cluster["keypoints_query"], dtype=np.float64)

    if not (
        len(mask)
        == len(point_ids)
        == len(keypoint_indices)
        == len(keypoints_2d)
        == len(support_mapping)
    ):
        raise RuntimeError(f"Array length mismatch for {query}")

    inlier_ids = point_ids[mask]
    inlier_keypoint_indices = keypoint_indices[mask]
    inlier_keypoints_2d = keypoints_2d[mask]

    # Deduplicate query keypoints by their original keypoint index.
    # Multiple 3D correspondences can originate from the same 2D keypoint.
    _, unique_keypoint_positions = np.unique(
        inlier_keypoint_indices,
        return_index=True,
    )

    unique_2d = inlier_keypoints_2d[unique_keypoint_positions]

    # Deduplicate map points.
    unique_3d_ids = np.unique(inlier_ids)
    unique_3d_xyz = get_3d_points(reconstruction, unique_3d_ids)

    coverage = image_coverage(unique_2d)
    spatial = spatial_3d(unique_3d_xyz)

    # Convert db positions into reference image names.
    db_image_ids = cluster["db"]
    image_id_to_name = {
        image_id: image.name
        for image_id, image in reconstruction.images.items()
    }

    # Aggregate reference support across inlier correspondences.
    inlier_supporting_positions = set()
    references_per_correspondence = []

    # Aggregate support separately by unique 3D point.
    support_by_point = defaultdict(set)

    for i, is_inlier in enumerate(mask):
        if not is_inlier:
            continue

        point_id, db_positions = support_mapping[i]
        db_positions = set(int(x) for x in db_positions)

        references_per_correspondence.append(len(db_positions))
        inlier_supporting_positions.update(db_positions)
        support_by_point[int(point_id)].update(db_positions)

    # Resolve the union of reference positions to image names.
    supporting_reference_names = set()

    for position in inlier_supporting_positions:
        if position < 0 or position >= len(db_image_ids):
            raise IndexError(
                f"Invalid db position {position} for query {query}"
            )

        image_id = db_image_ids[position]

        if image_id in image_id_to_name:
            supporting_reference_names.add(image_id_to_name[image_id])

    # Number of distinct references supporting unique inlier 3D points.
    unique_point_support_positions = set()

    for positions in support_by_point.values():
        unique_point_support_positions.update(positions)

    unique_point_support_names = {
        image_id_to_name[db_image_ids[position]]
        for position in unique_point_support_positions
        if position < len(db_image_ids)
        and db_image_ids[position] in image_id_to_name
    }

    mean_refs_per_correspondence = (
        float(np.mean(references_per_correspondence))
        if references_per_correspondence else 0.0
    )

    return {
        "experiment": experiment,
        "image": query,
        "pnp_inliers": int(mask.sum()),
        "unique_inlier_3d_points": len(unique_3d_ids),
        "unique_inlier_query_keypoints": len(unique_2d),

        "inlier_supporting_references": len(supporting_reference_names),
        "unique_3d_point_supporting_references": (
            len(unique_point_support_names)
        ),
        "mean_references_per_inlier_correspondence": (
            mean_refs_per_correspondence
        ),

        **coverage,
        **spatial,

        "position_error_mm": float(error["position_error_mm"]),
        "rotation_error_deg": float(error["rotation_error_deg"]),
    }


def main():
    rows = []

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 100)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 100)

        run_dir = EXPERIMENT_ROOT / experiment / RUN_NAME

        reconstruction = pycolmap.Reconstruction(
            str(run_dir / "reconstruction")
        )

        with (run_dir / "localization_results.txt_logs.pkl").open("rb") as f:
            logs = pickle.load(f)

        errors = {
            row["image"]: row
            for row in read_csv(run_dir / "localization_pose_errors.csv")
        }

        for query, entry in logs["loc"].items():
            best = entry.get("best_cluster")

            if best is None:
                print(f"Skipping {query}: no best cluster")
                continue

            cluster = entry["log_clusters"][best]

            if cluster["PnP_ret"] is None:
                print(f"Skipping {query}: no PnP result")
                continue

            row = analyse_query(
                experiment,
                query,
                cluster,
                reconstruction,
                errors[query],
            )

            rows.append(row)

            print(
                f"{query:28s} "
                f"inliers={row['pnp_inliers']:4d} "
                f"unique3D={row['unique_inlier_3d_points']:4d} "
                f"unique2D={row['unique_inlier_query_keypoints']:4d} "
                f"refs={row['inlier_supporting_references']:2d} "
                f"mean_refs={row['mean_references_per_inlier_correspondence']:.2f} "
                f"2Dgrid={row['grid_cells']:2d}/16 "
                f"2Dbbox={row['bbox_fraction']:.3f} "
                f"3Dline={row['linearity_ratio']:.3f} "
                f"3Dplane={row['planarity_ratio']:.3f} "
                f"pos={row['position_error_mm']:7.2f}mm"
            )

    if not rows:
        raise RuntimeError("No query diagnostics generated.")

    output = DATA / "hloc" / "leaveout_geometry_diagnostics.csv"

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 100)
    print(f"Saved: {output}")
    print(f"Total queries: {len(rows)}")

    print("\nSPEARMAN CORRELATIONS WITH POSITION ERROR")
    metrics = [
        "unique_inlier_3d_points",
        "unique_inlier_query_keypoints",
        "inlier_supporting_references",
        "unique_3d_point_supporting_references",
        "mean_references_per_inlier_correspondence",
        "bbox_fraction",
        "grid_cells",
        "linearity_ratio",
        "planarity_ratio",
        "largest_eigenvalue",
        "middle_eigenvalue",
        "smallest_eigenvalue",
    ]

    for subset_name, subset in [
        ("ALL", rows),
        ("BEFORE_GAP", [r for r in rows if r["experiment"] == "before_gap"]),
        ("AFTER_GAP", [r for r in rows if r["experiment"] == "after_gap"]),
        ("CONTROL", [r for r in rows if r["experiment"] == "control"]),
    ]:
        print(f"\n{subset_name} (n={len(subset)})")

        if len(subset) < 3:
            continue

        y = np.asarray(
            [r["position_error_mm"] for r in subset],
            dtype=float,
        )

        for metric in metrics:
            x = np.asarray([r[metric] for r in subset], dtype=float)

            valid = np.isfinite(x) & np.isfinite(y)

            if valid.sum() < 3 or np.std(x[valid]) == 0:
                continue

            rho, p = spearmanr(x[valid], y[valid])

            print(
                f"{metric:48s} "
                f"rho={rho:+.3f}  p={p:.4g}"
            )


if __name__ == "__main__":
    main()
