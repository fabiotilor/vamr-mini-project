#!/usr/bin/env python3

import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pycolmap
from scipy.stats import spearmanr


ROOT = Path("data/01_peanuts_light")
EXPERIMENTS = {
    "before_gap": ROOT / "leaveout_experiments/before_gap",
    "after_gap": ROOT / "leaveout_experiments/after_gap",
    "control": ROOT / "leaveout_experiments/control",
}

OUTPUT = ROOT / "hloc/pnp_conditioning_diagnostics.csv"

# Dimensionless finite-difference perturbation.
EPS = 1e-6


def load_logs(experiment):
    path = experiment / "localization_results.txt_logs.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def load_reconstruction(experiment):
    path = experiment / "reconstruction"
    return pycolmap.Reconstruction(str(path))


def get_point_xyz(reconstruction, point_id):
    point = reconstruction.points3D[int(point_id)]
    return np.asarray(point.xyz, dtype=np.float64)


def camera_parameters(camera):
    p = np.asarray(camera.params, dtype=np.float64)

    K = np.array([
        [p[0], 0.0, p[2]],
        [0.0, p[1], p[3]],
        [0.0, 0.0, 1.0],
    ])

    # OPENCV: k1, k2, p1, p2
    distortion = p[4:8].reshape(1, 4)

    return K, distortion


def project_points(points3D, R, t, K, distortion):
    rvec, _ = cv2.Rodrigues(R)

    projected, _ = cv2.projectPoints(
        np.asarray(points3D, dtype=np.float64),
        rvec,
        np.asarray(t, dtype=np.float64).reshape(3, 1),
        K,
        distortion,
    )

    return projected.reshape(-1, 2)


def calculate_jacobian(points3D, pose, camera):
    """
    Compute the finite-difference reprojection Jacobian.

    Perturbation convention:
        R_new = Exp(delta_rotation) @ R
        t_new = Exp(delta_rotation) @ t + depth * delta_translation

    Parameter vector:
        [rotation_x, rotation_y, rotation_z,
         translation_x / depth,
         translation_y / depth,
         translation_z / depth]

    Thus all six parameters are dimensionless.
    """

    K, distortion = camera_parameters(camera)

    R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    t = np.asarray(pose.translation, dtype=np.float64).reshape(3)

    camera_points = (R @ points3D.T).T + t

    positive_depth = camera_points[:, 2] > 1e-6

    points3D = points3D[positive_depth]
    camera_points = camera_points[positive_depth]

    if len(points3D) < 6:
        raise ValueError("Fewer than six points have positive camera depth.")

    depth_scale = float(np.median(camera_points[:, 2]))

    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("Invalid median scene depth.")

    base = project_points(points3D, R, t, K, distortion)
    J = np.zeros((2 * len(points3D), 6), dtype=np.float64)

    for j in range(6):
        delta = np.zeros(6, dtype=np.float64)
        delta[j] = EPS

        def perturbed_projection(sign):
            d = sign * delta

            rotation_vector = d[:3].reshape(3, 1)
            R_delta, _ = cv2.Rodrigues(rotation_vector)

            translation_delta = depth_scale * d[3:]

            R_new = R_delta @ R
            t_new = R_delta @ t + translation_delta

            return project_points(
                points3D, R_new, t_new, K, distortion
            )

        plus = perturbed_projection(+1.0)
        minus = perturbed_projection(-1.0)

        derivative = (plus - minus) / (2.0 * EPS)
        J[:, j] = derivative.reshape(-1)

    residuals = base - np.zeros_like(base)

    # Singular values of the Jacobian.
    singular_values = np.linalg.svd(J, compute_uv=False)

    # Normalize singular values by sqrt(number of observations).
    normalized_singular_values = (
        singular_values / np.sqrt(len(points3D))
    )

    condition_number = (
        singular_values[0] / singular_values[-1]
        if singular_values[-1] > 0 else np.inf
    )

    return {
        "num_points": len(points3D),
        "median_depth": depth_scale,
        "rms_reprojection": float(
            np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))
        ),
        "singular_values": singular_values,
        "normalized_singular_values": normalized_singular_values,
        "condition_number": float(condition_number),
        "min_singular_value": float(singular_values[-1]),
        "max_singular_value": float(singular_values[0]),
    }


def get_correspondences(cluster, reconstruction):
    mkp_idxs, support_mapping = cluster["keypoint_index_to_db"]
    point_ids = cluster["points3D_ids"]
    inlier_mask = np.asarray(
        cluster["PnP_ret"]["inlier_mask"], dtype=bool
    )

    query_keypoints = np.asarray(
        cluster["keypoints_query"], dtype=np.float64
    )

    if not (
        len(mkp_idxs)
        == len(support_mapping)
        == len(point_ids)
        == len(inlier_mask)
    ):
        raise ValueError("Correspondence arrays have inconsistent lengths.")

    points = []
    pixels = []
    keypoint_indices = []
    support_counts = []

    for i in np.flatnonzero(inlier_mask):
        keypoint_idx = int(mkp_idxs[i])
        point_id = int(point_ids[i])

        if point_id not in reconstruction.points3D:
            continue

        points.append(get_point_xyz(reconstruction, point_id))
        pixels.append(query_keypoints[keypoint_idx])
        keypoint_indices.append(keypoint_idx)

        # Each entry is (point3D_id, [database image positions]).
        support_counts.append(len(support_mapping[i][1]))

    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(pixels, dtype=np.float64),
        np.asarray(keypoint_indices, dtype=np.int64),
        np.asarray(support_counts, dtype=np.int64),
    )


def select_unique_keypoints(
    points, pixels, keypoint_indices, support_counts
):
    """
    Retain one correspondence per query keypoint.
    Choose the one with the largest reference-image support.
    """

    selected = {}

    for i, keypoint_idx in enumerate(keypoint_indices):
        previous = selected.get(int(keypoint_idx))

        if (
            previous is None
            or support_counts[i] > support_counts[previous]
        ):
            selected[int(keypoint_idx)] = i

    indices = np.asarray(list(selected.values()), dtype=np.int64)

    return points[indices], pixels[indices]


def analyze_query(experiment_name, experiment, query, cluster, reconstruction):
    pnp = cluster["PnP_ret"]

    if pnp is None:
        return None

    pose = pnp["cam_from_world"]
    camera = pnp["camera"]

    points, pixels, keypoint_indices, support_counts = (
        get_correspondences(cluster, reconstruction)
    )

    if len(points) < 6:
        return None

    unique_points, unique_pixels = select_unique_keypoints(
        points,
        pixels,
        keypoint_indices,
        support_counts,
    )

    result = {
        "experiment": experiment_name,
        "query": query,
        "reported_inliers": int(pnp["num_inliers"]),
        "valid_inliers": len(points),
        "unique_2d_keypoints": len(unique_points),
        "duplicate_correspondences": len(points) - len(unique_points),
        "mean_reference_support": float(np.mean(support_counts)),
    }

    for label, selected_points in [
        ("all", points),
        ("unique", unique_points),
    ]:
        metrics = calculate_jacobian(
            selected_points, pose, camera
        )

        result[f"{label}_num_points"] = metrics["num_points"]
        result[f"{label}_median_depth"] = metrics["median_depth"]
        result[f"{label}_condition"] = metrics["condition_number"]
        result[f"{label}_sigma_min"] = metrics["min_singular_value"]
        result[f"{label}_sigma_max"] = metrics["max_singular_value"]

        for i, value in enumerate(metrics["normalized_singular_values"]):
            result[f"{label}_s{i + 1}"] = float(value)

    return result


def print_summary(df):
    print("\n" + "=" * 110)
    print("PNP CONDITIONING SUMMARY")
    print("=" * 110)

    columns = [
        "all_condition",
        "unique_condition",
        "all_sigma_min",
        "unique_sigma_min",
    ]

    for experiment, group in df.groupby("experiment", sort=False):
        print(f"\n{experiment.upper()} (n={len(group)})")

        for column in columns:
            values = group[column].to_numpy(dtype=float)

            print(
                f"{column:24s} "
                f"median={np.median(values):12.4f} "
                f"mean={np.mean(values):12.4f} "
                f"min={np.min(values):12.4f} "
                f"max={np.max(values):12.4f}"
            )

    print("\n" + "=" * 110)
    print("CONDITIONING VS POSITION ERROR")
    print("=" * 110)

    geometry_path = ROOT / "hloc/leaveout_geometry_diagnostics.csv"

    if not geometry_path.exists():
        print("Geometry diagnostics CSV not found. Skipping correlations.")
        return

    geometry = pd.read_csv(geometry_path)

    print("Geometry CSV columns:", list(geometry.columns))

    # Find a query-name column and a position-error column.
    query_col = next(
        (c for c in geometry.columns if c.lower() in ["query", "image", "name"]),
        None,
    )

    error_col = next(
        (
            c for c in geometry.columns
            if "position" in c.lower() and "error" in c.lower()
        ),
        None,
    )

    if query_col is None or error_col is None:
        print("Could not identify query and position-error columns.")
        return

    merged = df.merge(
        geometry[[query_col, error_col]],
        left_on="query",
        right_on=query_col,
        how="inner",
    )

    if len(merged) < 4:
        print("Not enough matched queries for correlation.")
        return

    print(f"Matched queries: {len(merged)}")

    for metric in [
        "all_condition",
        "unique_condition",
        "all_sigma_min",
        "unique_sigma_min",
    ]:
        rho, p = spearmanr(
            merged[metric],
            merged[error_col],
            nan_policy="omit",
        )

        print(
            f"{metric:24s} "
            f"Spearman rho={rho:+.3f}, p={p:.5g}"
        )


def main():
    rows = []

    for experiment_name, experiment in EXPERIMENTS.items():
        print("\n" + "=" * 90)
        print(f"EXPERIMENT: {experiment_name}")
        print("=" * 90)

        logs = load_logs(experiment)
        reconstruction = load_reconstruction(experiment)

        loc = logs["loc"]

        for query, query_log in loc.items():
            clusters = query_log.get("log_clusters", [])

            if not clusters:
                print(f"Skipping {query}: no clusters")
                continue

            # The first cluster is the one used in the existing evaluation.
            cluster = clusters[0]

            if cluster.get("PnP_ret") is None:
                print(f"Skipping {query}: no PnP result")
                continue

            result = analyze_query(
                experiment_name,
                experiment,
                query,
                cluster,
                reconstruction,
            )

            if result is None:
                print(f"Skipping {query}: insufficient valid correspondences")
                continue

            rows.append(result)

            print(
                f"{query:28s} "
                f"inliers={result['valid_inliers']:4d} "
                f"unique2D={result['unique_2d_keypoints']:4d} "
                f"cond={result['all_condition']:10.2f} "
                f"unique_cond={result['unique_condition']:10.2f} "
                f"sigma_min={result['all_sigma_min']:.5f} "
                f"unique_sigma_min={result['unique_sigma_min']:.5f}"
            )

    if not rows:
        raise RuntimeError("No valid query results were produced.")

    df = pd.DataFrame(rows)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print_summary(df)

    print(f"\nSaved results to:\n{OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
