#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
OUTPUT = DATA / "hloc/full_coverage_no_query"

LOG_PATH = OUTPUT / "localization_results.txt_logs.pkl"
ERROR_PATH = OUTPUT / "common_map_comparison.csv"
MAP_PATH = DATA / "reconstruction_superpoint_common"
OUT_PATH = OUTPUT / "bootstrap_stability_no_ransac.csv"

N_TRIALS = 200
KEEP_FRACTION = 0.70
MIN_POINTS = 6
RANDOM_SEED = 20261128


def frame_index(name):
    return int(Path(name).stem.split("_")[-1])


def pose_components(pose):
    R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    t = np.asarray(pose.translation, dtype=np.float64).reshape(3)
    C = -R.T @ t
    return R, t, C


def camera_parameters(camera):
    params = np.asarray(camera.params, dtype=np.float64)

    if camera.model_name == "OPENCV":
        if len(params) != 8:
            raise ValueError(
                f"Expected 8 OPENCV parameters, got {len(params)}"
            )

        fx, fy, cx, cy, k1, k2, p1, p2 = params

        K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        distortion = np.array(
            [k1, k2, p1, p2], dtype=np.float64
        )

    else:
        raise ValueError(
            f"Unexpected camera model: {camera.model_name}"
        )

    return K, distortion


def select_unique_correspondences(cluster, reconstruction):
    pnp = cluster["PnP_ret"]

    mask = np.asarray(pnp["inlier_mask"], dtype=bool)
    point_ids = np.asarray(cluster["points3D_ids"], dtype=np.int64)
    query_keypoints = np.asarray(
        cluster["keypoints_query"], dtype=np.float64
    )

    keypoint_indices, support_mapping = (
        cluster["keypoint_index_to_db"]
    )

    keypoint_indices = np.asarray(
        keypoint_indices, dtype=np.int64
    )

    lengths = {
        len(mask),
        len(point_ids),
        len(query_keypoints),
        len(keypoint_indices),
        len(support_mapping),
    }

    if len(lengths) != 1:
        raise RuntimeError("Correspondence-array lengths differ.")

    selected = {}

    for i in np.flatnonzero(mask):
        point_id = int(point_ids[i])
        keypoint_idx = int(keypoint_indices[i])

        if point_id not in reconstruction.points3D:
            continue

        support = len(support_mapping[i][1])

        previous = selected.get(keypoint_idx)

        if previous is None or support > previous["support"]:
            selected[keypoint_idx] = {
                "point_id": point_id,
                "support": support,
                "pixel": query_keypoints[i],
            }

    points3D = []
    pixels = []

    for item in selected.values():
        points3D.append(
            reconstruction.points3D[item["point_id"]].xyz
        )
        pixels.append(item["pixel"])

    return (
        np.asarray(points3D, dtype=np.float64),
        np.asarray(pixels, dtype=np.float64),
    )


def estimate_epnp_lm(points3D, pixels, K, distortion):
    """
    Estimate with EPnP, then refine on exactly the same points.

    No RANSAC, no inlier selection, and no correspondence rejection.
    """

    success, rvec, tvec = cv2.solvePnP(
        objectPoints=np.ascontiguousarray(
            points3D, dtype=np.float64
        ),
        imagePoints=np.ascontiguousarray(
            pixels, dtype=np.float64
        ),
        cameraMatrix=K,
        distCoeffs=distortion,
        flags=cv2.SOLVEPNP_EPNP,
    )

    if not success:
        return None

    try:
        rvec, tvec = cv2.solvePnPRefineLM(
            objectPoints=np.ascontiguousarray(
                points3D, dtype=np.float64
            ),
            imagePoints=np.ascontiguousarray(
                pixels, dtype=np.float64
            ),
            cameraMatrix=K,
            distCoeffs=distortion,
            rvec=np.asarray(rvec, dtype=np.float64),
            tvec=np.asarray(tvec, dtype=np.float64),
        )
    except cv2.error:
        return None

    R, _ = cv2.Rodrigues(rvec)
    t = np.asarray(tvec, dtype=np.float64).reshape(3)

    if not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
        return None

    # Reject solutions that put most sampled points behind the camera.
    camera_points = (R @ points3D.T).T + t
    positive_depth_fraction = np.mean(camera_points[:, 2] > 0)

    if positive_depth_fraction < 0.95:
        return None

    C = -R.T @ t

    return R, t, C


def rotation_difference_deg(R1, R2):
    relative = R1 @ R2.T
    return float(
        np.degrees(
            Rotation.from_matrix(relative).magnitude()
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

    reconstruction = pycolmap.Reconstruction(str(MAP_PATH))

    error_by_name = {}

    with ERROR_PATH.open() as f:
        for row in csv.DictReader(f):
            error_by_name[row["image"]] = row

    print("Queries:", len(logs["loc"]))
    print("Map images:", len(reconstruction.images))
    print("Map points:", len(reconstruction.points3D))
    print("Trials per query:", N_TRIALS)
    print("Correspondence retention:", KEEP_FRACTION)
    print("Estimator: EPnP + LM, no RANSAC")

    rows = []

    print("\n" + "=" * 75)
    print("RUNNING NO-RANSAC BOOTSTRAP")
    print("=" * 75)

    for query_name, query_log in logs["loc"].items():

        if query_name not in error_by_name:
            continue

        candidates = []

        for cluster in query_log.get("log_clusters", []):
            pnp = cluster.get("PnP_ret")

            if isinstance(pnp, dict) and "inlier_mask" in pnp:
                candidates.append(cluster)

        if not candidates:
            print("WARNING: no PnP cluster:", query_name)
            continue

        cluster = max(
            candidates,
            key=lambda c: int(
                c["PnP_ret"].get("num_inliers", 0)
            ),
        )

        original_pose = cluster["PnP_ret"]["cam_from_world"]
        camera = cluster["PnP_ret"]["camera"]

        K, distortion = camera_parameters(camera)

        points3D, pixels = select_unique_correspondences(
            cluster, reconstruction
        )

        if len(points3D) < MIN_POINTS:
            print("WARNING: too few correspondences:", query_name)
            continue

        R_ref, _, C_ref = pose_components(original_pose)

        n_keep = max(
            MIN_POINTS,
            int(round(len(points3D) * KEEP_FRACTION)),
        )

        position_deviations = []
        rotation_deviations = []
        failures = 0

        for _ in range(N_TRIALS):
            indices = rng.choice(
                len(points3D),
                size=n_keep,
                replace=False,
            )

            estimate = estimate_epnp_lm(
                points3D[indices],
                pixels[indices],
                K,
                distortion,
            )

            if estimate is None:
                failures += 1
                continue

            R, _, C = estimate

            position_deviations.append(
                float(np.linalg.norm(C - C_ref) * 1000.0)
            )

            rotation_deviations.append(
                rotation_difference_deg(R, R_ref)
            )

        pos = summarize(position_deviations)
        rot = summarize(rotation_deviations)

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
            "unique_correspondences": len(points3D),
            "sampled_correspondences": n_keep,
            "trials": N_TRIALS,
            "successful_trials": len(position_deviations),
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
            f"N={len(points3D):3d} | "
            f"success={len(position_deviations):3d}/{N_TRIALS} | "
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
    print("STABILITY VS ORIGINAL POSITION ERROR")
    print("=" * 90)

    from scipy.stats import spearmanr

    for key, label in [
        ("position_deviation_median_mm", "Position deviation median"),
        ("position_deviation_p90_mm", "Position deviation P90"),
        ("rotation_deviation_median_deg", "Rotation deviation median"),
    ]:
        x = np.asarray([r[key] for r in rows], dtype=float)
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
    print("Completed.")


if __name__ == "__main__":
    main()
