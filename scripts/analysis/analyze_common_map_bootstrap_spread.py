#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path

import cv2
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

OUT_PATH = OUTPUT / "bootstrap_spread_diagnostics.csv"

N_TRIALS = 200
KEEP_FRACTION = 0.70
RANDOM_SEED = 20261129
MIN_POINTS = 6


def frame_index(name):
    return int(Path(name).stem.split("_")[-1])


def pose_components(pose):
    R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    t = np.asarray(pose.translation, dtype=np.float64).reshape(3)
    C = -R.T @ t
    return R, t, C


def camera_parameters(camera):
    params = np.asarray(camera.params, dtype=np.float64)

    if camera.model_name != "OPENCV" or len(params) != 8:
        raise ValueError(
            f"Expected OPENCV camera with 8 parameters, got "
            f"{camera.model_name}, {len(params)}"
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

    return K, distortion


def select_unique_correspondences(cluster, reconstruction):
    pnp = cluster["PnP_ret"]

    mask = np.asarray(pnp["inlier_mask"], dtype=bool)
    point_ids = np.asarray(cluster["points3D_ids"], dtype=np.int64)
    pixels_all = np.asarray(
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
        len(pixels_all),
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
                "pixel": pixels_all[i],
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
    if len(points3D) < MIN_POINTS:
        return None

    try:
        success, rvec, tvec = cv2.solvePnP(
            np.ascontiguousarray(points3D, dtype=np.float64),
            np.ascontiguousarray(pixels, dtype=np.float64),
            K,
            distortion,
            flags=cv2.SOLVEPNP_EPNP,
        )

        if not success:
            return None

        rvec, tvec = cv2.solvePnPRefineLM(
            np.ascontiguousarray(points3D, dtype=np.float64),
            np.ascontiguousarray(pixels, dtype=np.float64),
            K,
            distortion,
            np.asarray(rvec, dtype=np.float64),
            np.asarray(tvec, dtype=np.float64),
        )

        R, _ = cv2.Rodrigues(rvec)
        t = np.asarray(tvec, dtype=np.float64).reshape(3)

        camera_points = (R @ points3D.T).T + t

        if np.mean(camera_points[:, 2] > 0) < 0.95:
            return None

        if not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
            return None

        C = -R.T @ t

        return R, t, C

    except cv2.error:
        return None


def rotation_distance_deg(R1, R2):
    return float(
        np.degrees(
            Rotation.from_matrix(R1 @ R2.T).magnitude()
        )
    )


def distribution_summary(values):
    values = np.asarray(values, dtype=float)

    return {
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "std": float(np.std(values)),
    }


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    print("Loading common map and localization logs...")

    with LOG_PATH.open("rb") as f:
        logs = pickle.load(f)

    reconstruction = pycolmap.Reconstruction(str(MAP_PATH))

    error_by_name = {}

    with ERROR_PATH.open() as f:
        for row in csv.DictReader(f):
            error_by_name[row["image"]] = row

    rows = []

    for query_name, query_log in logs["loc"].items():

        if query_name not in error_by_name:
            continue

        candidates = [
            c for c in query_log.get("log_clusters", [])
            if isinstance(c.get("PnP_ret"), dict)
            and "inlier_mask" in c["PnP_ret"]
        ]

        if not candidates:
            print("No valid PnP cluster:", query_name)
            continue

        cluster = max(
            candidates,
            key=lambda c: int(
                c["PnP_ret"].get("num_inliers", 0)
            ),
        )

        original_pose = cluster["PnP_ret"]["cam_from_world"]
        camera = cluster["PnP_ret"]["camera"]

        R_hloc, _, C_hloc = pose_components(original_pose)
        K, distortion = camera_parameters(camera)

        points3D, pixels = select_unique_correspondences(
            cluster, reconstruction
        )

        if len(points3D) < MIN_POINTS:
            continue

        # Full-correspondence EPnP + LM reference.
        full_estimate = estimate_epnp_lm(
            points3D, pixels, K, distortion
        )

        if full_estimate is None:
            print("Full-data EPnP failed:", query_name)
            continue

        R_full, _, C_full = full_estimate

        n_keep = max(
            MIN_POINTS,
            int(round(len(points3D) * KEEP_FRACTION))
        )

        trial_centres = []
        trial_rotations = []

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

            trial_centres.append(C)
            trial_rotations.append(R)

        if len(trial_centres) < 10:
            print("Too few successful trials:", query_name)
            continue

        trial_centres = np.asarray(trial_centres)
        trial_rotations = np.asarray(trial_rotations)

        # Central position and rotation of the bootstrap distribution.
        C_boot_mean = np.mean(trial_centres, axis=0)
        R_boot_mean = Rotation.from_matrix(
            trial_rotations
        ).mean().as_matrix()

        # Actual spread around the bootstrap distribution's own centre.
        position_spread = np.linalg.norm(
            trial_centres - C_boot_mean,
            axis=1
        ) * 1000.0

        rotation_spread = np.array([
            rotation_distance_deg(R, R_boot_mean)
            for R in trial_rotations
        ])

        pos = distribution_summary(position_spread)
        rot = distribution_summary(rotation_spread)

        # Shift of the bootstrap centre relative to full-data EPnP.
        bootstrap_shift_mm = (
            np.linalg.norm(C_boot_mean - C_full) * 1000.0
        )

        bootstrap_rotation_shift_deg = rotation_distance_deg(
            R_boot_mean, R_full
        )

        # Difference between full-data EPnP and original HLoc.
        full_vs_hloc_position_mm = (
            np.linalg.norm(C_full - C_hloc) * 1000.0
        )

        full_vs_hloc_rotation_deg = rotation_distance_deg(
            R_full, R_hloc
        )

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
            "successful_trials": len(trial_centres),
            "failed_trials": failures,

            "position_spread_median_mm": pos["median"],
            "position_spread_p90_mm": pos["p90"],
            "position_spread_p95_mm": pos["p95"],
            "position_spread_std_mm": pos["std"],

            "rotation_spread_median_deg": rot["median"],
            "rotation_spread_p90_deg": rot["p90"],
            "rotation_spread_p95_deg": rot["p95"],
            "rotation_spread_std_deg": rot["std"],

            "bootstrap_shift_from_full_mm": bootstrap_shift_mm,
            "bootstrap_rotation_shift_from_full_deg":
                bootstrap_rotation_shift_deg,

            "full_epnp_vs_hloc_position_mm":
                full_vs_hloc_position_mm,
            "full_epnp_vs_hloc_rotation_deg":
                full_vs_hloc_rotation_deg,
        }

        rows.append(row)

        print(
            f"{row['frame']:4d} | "
            f"N={len(points3D):3d} | "
            f"spread={pos['median']:6.2f} mm "
            f"(P90 {pos['p90']:6.2f}) | "
            f"rot spread={rot['median']:.3f} deg | "
            f"bootstrap shift={bootstrap_shift_mm:6.2f} mm | "
            f"full-vs-HLoc={full_vs_hloc_position_mm:6.2f} mm"
        )

    rows.sort(key=lambda r: r["frame"])

    if not rows:
        raise RuntimeError("No valid results.")

    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    regions = {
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

    metrics = [
        ("Position spread median", "position_spread_median_mm"),
        ("Position spread P90", "position_spread_p90_mm"),
        ("Rotation spread median", "rotation_spread_median_deg"),
        ("Rotation spread P90", "rotation_spread_p90_deg"),
        ("Bootstrap shift from full", "bootstrap_shift_from_full_mm"),
        ("Full EPnP vs HLoc position", "full_epnp_vs_hloc_position_mm"),
    ]

    for region, subset in regions.items():
        print(f"\n{region}, n={len(subset)}")

        for label, key in metrics:
            values = np.asarray(
                [r[key] for r in subset], dtype=float
            )

            print(
                f"{label:32s} "
                f"median={np.median(values):8.3f} "
                f"mean={np.mean(values):8.3f}"
            )

    print("\n" + "=" * 90)
    print("CORRELATION WITH ABSOLUTE POSITION ERROR")
    print("=" * 90)

    for key, label in [
        ("position_spread_median_mm", "Position spread median"),
        ("position_spread_p90_mm", "Position spread P90"),
        ("rotation_spread_median_deg", "Rotation spread median"),
        ("bootstrap_shift_from_full_mm", "Bootstrap shift"),
        ("full_epnp_vs_hloc_position_mm", "Full EPnP vs HLoc shift"),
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
                f"rho={rho:+.3f} p={p:.4f}"
            )

    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()
