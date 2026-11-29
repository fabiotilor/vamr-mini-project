#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
OUTPUT = DATA / "hloc/full_coverage_no_query"

LOG_PATH = OUTPUT / "localization_results.txt_logs.pkl"
ERROR_PATH = OUTPUT / "common_map_comparison.csv"
MAP_PATH = DATA / "reconstruction_superpoint_common"

OUT_PATH = OUTPUT / "bootstrap_stability.csv"

N_TRIALS = 200
KEEP_FRACTION = 0.70
MIN_POINTS = 6
RANDOM_SEED = 20261127


def frame_index(name):
    try:
        return int(Path(name).stem.split("_")[-1])
    except (ValueError, IndexError):
        return None


def find_best_cluster(query_log):
    candidates = []

    for cluster in query_log.get("log_clusters", []):
        pnp = cluster.get("PnP_ret")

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


def pose_components(pose):
    R = np.asarray(
        pose.rotation.matrix(), dtype=np.float64
    )
    t = np.asarray(
        pose.translation, dtype=np.float64
    ).reshape(3)

    # Camera centre in world coordinates.
    C = -R.T @ t

    return R, t, C


def estimate_pose(camera, points3D, pixels):
    """
    Re-estimate pose with PyCOLMAP using a sampled subset.

    No RANSAC is used here: this is a controlled stability test
    on correspondences that were already PnP inliers.
    """

    result = pycolmap.estimate_and_refine_absolute_pose(
        points2D=np.asarray(pixels, dtype=np.float64),
        points3D=np.asarray(points3D, dtype=np.float64),
        camera=camera,
        estimation_options={
            "ransac": {
                "max_error": 4.0,
                "min_inlier_ratio": 0.0,
                "confidence": 0.99,
                "max_num_trials": 1000,
            }
        },
    )

    if result is None:
        return None

    if not isinstance(result, dict):
        return None

    if result.get("cam_from_world") is None:
        return None

    return result["cam_from_world"]


def select_unique_correspondences(
    cluster, reconstruction
):
    pnp = cluster["PnP_ret"]

    mask = np.asarray(
        pnp["inlier_mask"], dtype=bool
    )

    point_ids = np.asarray(
        cluster["points3D_ids"], dtype=np.int64
    )

    query_keypoints = np.asarray(
        cluster["keypoints_query"], dtype=np.float64
    )

    keypoint_indices, support_mapping = (
        cluster["keypoint_index_to_db"]
    )

    keypoint_indices = np.asarray(
        keypoint_indices, dtype=np.int64
    )

    if not (
        len(mask)
        == len(point_ids)
        == len(query_keypoints)
        == len(keypoint_indices)
        == len(support_mapping)
    ):
        raise RuntimeError(
            "Inconsistent correspondence-array lengths."
        )

    selected = {}

    for i in np.flatnonzero(mask):
        point_id = int(point_ids[i])
        keypoint_idx = int(keypoint_indices[i])

        if point_id not in reconstruction.points3D:
            continue

        support = len(support_mapping[i][1])

        previous = selected.get(keypoint_idx)

        if (
            previous is None
            or support > previous["support"]
        ):
            selected[keypoint_idx] = {
                "point_id": point_id,
                "support": support,
                "pixel": query_keypoints[i],
            }

    points = []
    pixels = []

    for item in selected.values():
        points.append(
            reconstruction.points3D[
                item["point_id"]
            ].xyz
        )
        pixels.append(item["pixel"])

    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(pixels, dtype=np.float64),
    )


def rotation_difference_deg(R1, R2):
    R_delta = R1 @ R2.T
    return float(
        np.degrees(
            Rotation.from_matrix(R_delta).magnitude()
        )
    )


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "median": np.nan,
            "mean": np.nan,
            "p90": np.nan,
            "p95": np.nan,
            "std": np.nan,
        }

    return {
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "std": float(np.std(values)),
    }


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    print("=" * 75)
    print("LOADING COMMON MAP AND LOCALIZATION LOGS")
    print("=" * 75)

    with LOG_PATH.open("rb") as f:
        logs = pickle.load(f)

    reconstruction = pycolmap.Reconstruction(
        str(MAP_PATH)
    )

    error_by_name = {}

    with ERROR_PATH.open() as f:
        for row in csv.DictReader(f):
            error_by_name[row["image"]] = row

    print("Queries:", len(logs["loc"]))
    print("Map images:", len(reconstruction.images))
    print("Map points:", len(reconstruction.points3D))
    print("Bootstrap trials per query:", N_TRIALS)
    print("Correspondence retention:", KEEP_FRACTION)

    rows = []

    print("\n" + "=" * 75)
    print("RUNNING BOOTSTRAP PNP")
    print("=" * 75)

    for query_name, query_log in logs["loc"].items():

        if query_name not in error_by_name:
            continue

        cluster = find_best_cluster(query_log)

        if cluster is None:
            print("WARNING: no PnP cluster:", query_name)
            continue

        original_pose = cluster["PnP_ret"]["cam_from_world"]
        camera = cluster["PnP_ret"]["camera"]

        points, pixels = select_unique_correspondences(
            cluster, reconstruction
        )

        if len(points) < MIN_POINTS:
            print("WARNING: too few unique points:", query_name)
            continue

        R_ref, t_ref, C_ref = pose_components(
            original_pose
        )

        n_keep = max(
            MIN_POINTS,
            int(round(len(points) * KEEP_FRACTION))
        )

        position_errors = []
        rotation_errors = []
        failures = 0

        for trial in range(N_TRIALS):

            indices = rng.choice(
                len(points),
                size=n_keep,
                replace=False,
            )

            sampled_points = points[indices]
            sampled_pixels = pixels[indices]

            try:
                pose = estimate_pose(
                    camera,
                    sampled_points,
                    sampled_pixels,
                )
            except Exception:
                pose = None

            if pose is None:
                failures += 1
                continue

            R, t, C = pose_components(pose)

            position_errors.append(
                float(np.linalg.norm(C - C_ref) * 1000.0)
            )

            rotation_errors.append(
                rotation_difference_deg(R, R_ref)
            )

        pos = summarize(position_errors)
        rot = summarize(rotation_errors)

        error_row = error_by_name[query_name]

        row = {
            "image": query_name,
            "frame": frame_index(query_name),
            "original_position_error_mm": float(
                error_row["common_position_error_mm"]
            ),
            "original_rotation_error_deg": float(
                error_row["common_rotation_error_deg"]
            ),
            "unique_correspondences": len(points),
            "sampled_correspondences": n_keep,
            "trials": N_TRIALS,
            "successful_trials": len(position_errors),
            "failed_trials": failures,
            "failure_rate": failures / N_TRIALS,

            "position_deviation_median_mm": pos["median"],
            "position_deviation_mean_mm": pos["mean"],
            "position_deviation_p90_mm": pos["p90"],
            "position_deviation_p95_mm": pos["p95"],
            "position_deviation_std_mm": pos["std"],

            "rotation_deviation_median_deg": rot["median"],
            "rotation_deviation_mean_deg": rot["mean"],
            "rotation_deviation_p90_deg": rot["p90"],
            "rotation_deviation_p95_deg": rot["p95"],
            "rotation_deviation_std_deg": rot["std"],
        }

        rows.append(row)

        print(
            f"{row['frame']:4d} | "
            f"N={len(points):3d} | "
            f"success={len(position_errors):3d}/{N_TRIALS} | "
            f"position median={pos['median']:7.2f} mm | "
            f"position P90={pos['p90']:7.2f} mm | "
            f"rotation median={rot['median']:6.3f} deg"
        )

    rows.sort(key=lambda r: r["frame"])

    if not rows:
        raise RuntimeError("No bootstrap results were produced.")

    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    regions = {
        "ALL": rows,
        "CONTROL": [
            r for r in rows if 500 <= r["frame"] <= 530
        ],
        "BEFORE_GAP": [
            r for r in rows if 1440 <= r["frame"] <= 1470
        ],
        "AFTER_GAP": [
            r for r in rows if 1615 <= r["frame"] <= 1650
        ],
    }

    print("\n" + "=" * 90)
    print("REGION SUMMARY")
    print("=" * 90)

    for name, subset in regions.items():
        if not subset:
            continue

        print(f"\n{name} (n={len(subset)})")

        for label, key in [
            ("Position deviation median", "position_deviation_median_mm"),
            ("Position deviation P90", "position_deviation_p90_mm"),
            ("Position deviation std", "position_deviation_std_mm"),
            ("Rotation deviation median", "rotation_deviation_median_deg"),
            ("Rotation deviation P90", "rotation_deviation_p90_deg"),
            ("Failure rate", "failure_rate"),
        ]:
            values = np.asarray(
                [r[key] for r in subset], dtype=float
            )

            print(
                f"{label:32s} "
                f"median={np.median(values):9.3f} "
                f"mean={np.mean(values):9.3f}"
            )

    print("\n" + "=" * 90)
    print("BOOTSTRAP STABILITY VS ORIGINAL POSITION ERROR")
    print("=" * 90)

    for key, label in [
        ("position_deviation_median_mm", "Bootstrap position median"),
        ("position_deviation_p90_mm", "Bootstrap position P90"),
        ("rotation_deviation_median_deg", "Bootstrap rotation median"),
    ]:
        x = np.asarray(
            [r[key] for r in rows], dtype=float
        )
        y = np.asarray(
            [r["original_position_error_mm"] for r in rows],
            dtype=float,
        )

        valid = np.isfinite(x) & np.isfinite(y)

        if valid.sum() >= 4:
            rho, p = spearmanr(x[valid], y[valid])
            print(
                f"{label:32s} "
                f"rho={rho:+.3f} p={p:.4f} n={valid.sum()}"
            )

    print("\nSaved:", OUT_PATH)
    print("Bootstrap analysis completed.")


if __name__ == "__main__":
    main()
