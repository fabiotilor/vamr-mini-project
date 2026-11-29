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

OUTPUT = DATA / "hloc/correspondence_geometry_diagnostics.csv"


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def camera_center(image):
    pose = image.cam_from_world()
    R = pose.rotation.matrix()
    t = np.asarray(pose.translation)
    return -R.T @ t


def unit_vectors(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1)

    valid = norms > 1e-10

    if not np.any(valid):
        return np.empty((0, 3))

    return vectors[valid] / norms[valid, None]


def vector_coherence(vectors):
    directions = unit_vectors(vectors)

    if len(directions) == 0:
        return np.nan

    return float(np.linalg.norm(directions.mean(axis=0)))


def angular_spread_deg(vectors):
    """
    Mean pairwise angle between normalized vectors.
    """

    directions = unit_vectors(vectors)

    if len(directions) < 2:
        return np.nan

    dots = directions @ directions.T
    upper = dots[np.triu_indices(len(directions), k=1)]

    return float(
        np.degrees(
            np.mean(np.arccos(np.clip(upper, -1.0, 1.0)))
        )
    )


def percentile(values, q):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(np.percentile(values, q))


def load_errors(path):
    with path.open(newline="") as f:
        return {
            row["image"]: row
            for row in csv.DictReader(f)
        }


def select_unique_correspondences(
    point_ids,
    keypoint_indices,
    support_mapping,
    inlier_mask,
):
    """
    Select one correspondence per query keypoint.

    Selection rule matches analyze_pnp_conditioning.py:
    retain the correspondence with the largest reference support.
    """

    selected = {}

    for i in np.flatnonzero(inlier_mask):
        keypoint_idx = int(keypoint_indices[i])
        support_count = len(support_mapping[i][1])

        previous = selected.get(keypoint_idx)

        if (
            previous is None
            or support_count > len(support_mapping[previous][1])
        ):
            selected[keypoint_idx] = int(i)

    return np.asarray(list(selected.values()), dtype=np.int64)


def analyse_query(
    experiment,
    query,
    cluster,
    reconstruction,
    error,
):
    pnp = cluster["PnP_ret"]

    mask = np.asarray(pnp["inlier_mask"], dtype=bool)
    point_ids = np.asarray(cluster["points3D_ids"], dtype=np.int64)

    keypoint_indices, support_mapping = (
        cluster["keypoint_index_to_db"]
    )

    keypoint_indices = np.asarray(
        keypoint_indices,
        dtype=np.int64,
    )

    if not (
        len(mask)
        == len(point_ids)
        == len(keypoint_indices)
        == len(support_mapping)
    ):
        raise RuntimeError(
            f"Correspondence array mismatch: {query}"
        )

    inlier_indices = np.flatnonzero(mask)

    # One correspondence per 2D query keypoint.
    unique_indices = select_unique_correspondences(
        point_ids,
        keypoint_indices,
        support_mapping,
        mask,
    )

    # Query camera pose in map coordinates.
    pose = pnp["cam_from_world"]
    R_cw = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    t_cw = np.asarray(pose.translation, dtype=np.float64)

    query_center = -R_cw.T @ t_cw

    # Database image positions refer to cluster["db"].
    db_image_ids = cluster["db"]

    image_id_to_name = {
        image_id: image.name
        for image_id, image in reconstruction.images.items()
    }

    # Cache reference camera poses.
    reference_cache = {}

    for image_id in db_image_ids:
        if image_id not in reconstruction.images:
            continue

        image = reconstruction.images[image_id]
        ref_pose = image.cam_from_world()

        R_ref = np.asarray(
            ref_pose.rotation.matrix(),
            dtype=np.float64,
        )

        C_ref = -R_ref.T @ np.asarray(ref_pose.translation)

        # Camera optical axis, expressed in world/map coordinates.
        optical_axis = R_ref.T @ np.array([0.0, 0.0, 1.0])

        reference_cache[image_id] = {
            "name": image.name,
            "frame": frame_index(image.name),
            "center": C_ref,
            "optical_axis": optical_axis,
        }

    # ---------------------------------------------------------------
    # 1. Unique 3D points and query-camera-relative geometry
    # ---------------------------------------------------------------

    unique_point_ids = np.unique(point_ids[inlier_indices])

    xyz = np.asarray([
        reconstruction.points3D[int(pid)].xyz
        for pid in unique_point_ids
    ], dtype=np.float64)

    # Map/world coordinates -> estimated query-camera coordinates.
    camera_xyz = (R_cw @ xyz.T).T + t_cw

    positive = camera_xyz[:, 2] > 0
    positive_xyz = camera_xyz[positive]

    depths = positive_xyz[:, 2]

    # Bearing directions in query camera coordinates.
    bearings = unit_vectors(positive_xyz)

    if len(bearings):
        bearing_mean = bearings.mean(axis=0)
        bearing_coherence = float(np.linalg.norm(bearing_mean))
    else:
        bearing_coherence = np.nan

    # Covariance of the unique 3D points in query-camera coordinates.
    if len(positive_xyz) >= 3:
        covariance = np.cov(positive_xyz, rowvar=False)
        eigenvalues = np.maximum(
            np.linalg.eigvalsh(covariance),
            0.0,
        )

        smallest, middle, largest = eigenvalues

        camera_linearity = (
            float(middle / largest) if largest > 0 else np.nan
        )

        camera_planarity = (
            float(smallest / largest) if largest > 0 else np.nan
        )
    else:
        smallest = middle = largest = np.nan
        camera_linearity = np.nan
        camera_planarity = np.nan

    # ---------------------------------------------------------------
    # 2. Supporting reference images per unique 3D point
    # ---------------------------------------------------------------

    support_by_point = defaultdict(set)

    for i in inlier_indices:
        point_id = int(point_ids[i])
        _, positions = support_mapping[i]

        for position in positions:
            position = int(position)

            if 0 <= position < len(db_image_ids):
                image_id = db_image_ids[position]

                if image_id in reference_cache:
                    support_by_point[point_id].add(image_id)

    all_supporting_ids = set()

    for ids in support_by_point.values():
        all_supporting_ids.update(ids)

    reference_offsets = []
    reference_center_vectors = []
    reference_view_angles = []

    point_view_spreads = []
    point_view_coherences = []
    point_support_counts = []

    for point_id in unique_point_ids:
        point_id = int(point_id)

        ids = support_by_point.get(point_id, set())
        point_support_counts.append(len(ids))

        point_xyz = reconstruction.points3D[point_id].xyz

        viewing_directions = []

        for image_id in ids:
            ref = reference_cache[image_id]

            reference_offsets.append(
                abs(ref["frame"] - frame_index(query))
            )

            # Reference camera position relative to query camera.
            reference_center_vectors.append(
                ref["center"] - query_center
            )

            # Direction from reference camera to the 3D point.
            point_direction = point_xyz - ref["center"]
            point_direction_norm = np.linalg.norm(point_direction)

            if point_direction_norm < 1e-10:
                continue

            point_direction /= point_direction_norm

            # Angle between reference optical axis and point direction.
            dot = np.clip(
                np.dot(ref["optical_axis"], point_direction),
                -1.0,
                1.0,
            )

            reference_view_angles.append(
                np.degrees(np.arccos(dot))
            )

            # Viewing direction from the 3D point towards the camera.
            viewing_directions.append(
                ref["center"] - point_xyz
            )

        if len(viewing_directions) >= 2:
            point_view_spreads.append(
                angular_spread_deg(viewing_directions)
            )

            point_view_coherences.append(
                vector_coherence(viewing_directions)
            )

    # ---------------------------------------------------------------
    # 3. Overall support-camera distribution around query
    # ---------------------------------------------------------------

    reference_center_vectors = np.asarray(
        reference_center_vectors,
        dtype=np.float64,
    )

    if len(reference_center_vectors):
        reference_distances = np.linalg.norm(
            reference_center_vectors,
            axis=1,
        )
    else:
        reference_distances = np.array([])

    # Unique supporting reference cameras.
    unique_reference_ids = sorted(all_supporting_ids)

    unique_reference_vectors = np.asarray([
        reference_cache[image_id]["center"] - query_center
        for image_id in unique_reference_ids
    ], dtype=np.float64)

    unique_reference_frames = np.asarray([
        reference_cache[image_id]["frame"]
        for image_id in unique_reference_ids
    ], dtype=np.float64)

    if len(unique_reference_vectors):
        unique_reference_distances = np.linalg.norm(
            unique_reference_vectors,
            axis=1,
        )
    else:
        unique_reference_distances = np.array([])

    # ---------------------------------------------------------------
    # 4. Correspondence ambiguity
    # ---------------------------------------------------------------

    inlier_keypoints = keypoint_indices[inlier_indices]

    unique_2d_count = len(np.unique(inlier_keypoints))
    correspondence_count = len(inlier_indices)

    multiplicities = np.unique(
        inlier_keypoints,
        return_counts=True,
    )[1]

    # ---------------------------------------------------------------
    # 5. Output row
    # ---------------------------------------------------------------

    row = {
        "experiment": experiment,
        "image": query,

        "position_error_mm": float(error["position_error_mm"]),
        "rotation_error_deg": float(error["rotation_error_deg"]),

        "pnp_inliers": correspondence_count,
        "unique_2d_keypoints": unique_2d_count,
        "unique_3d_points": len(unique_point_ids),

        "duplicate_correspondences": (
            correspondence_count - unique_2d_count
        ),

        "max_correspondences_per_2d": (
            int(multiplicities.max()) if len(multiplicities) else 0
        ),

        # Query-relative 3D geometry.
        "positive_depth_fraction": float(np.mean(positive)),
        "median_depth": percentile(depths, 50),
        "depth_p10": percentile(depths, 10),
        "depth_p90": percentile(depths, 90),
        "depth_iqr": (
            percentile(depths, 75) - percentile(depths, 25)
            if len(depths) else np.nan
        ),

        "camera_spread_x": (
            float(np.std(positive_xyz[:, 0]))
            if len(positive_xyz) else np.nan
        ),
        "camera_spread_y": (
            float(np.std(positive_xyz[:, 1]))
            if len(positive_xyz) else np.nan
        ),
        "camera_spread_z": (
            float(np.std(positive_xyz[:, 2]))
            if len(positive_xyz) else np.nan
        ),

        "camera_linearity_ratio": camera_linearity,
        "camera_planarity_ratio": camera_planarity,
        "camera_smallest_eigenvalue": smallest,
        "camera_middle_eigenvalue": middle,
        "camera_largest_eigenvalue": largest,

        "bearing_coherence": bearing_coherence,

        # Reference support.
        "unique_supporting_references": len(unique_reference_ids),
        "mean_refs_per_3d_point": (
            float(np.mean(point_support_counts))
            if point_support_counts else np.nan
        ),
        "median_refs_per_3d_point": percentile(
            point_support_counts, 50
        ),

        "median_reference_frame_offset": percentile(
            np.abs(unique_reference_frames - frame_index(query)), 50
        ),
        "p90_reference_frame_offset": percentile(
            np.abs(unique_reference_frames - frame_index(query)), 90
        ),

        "median_reference_camera_distance": percentile(
            unique_reference_distances, 50
        ),

        "reference_camera_direction_coherence": vector_coherence(
            unique_reference_vectors
        ),

        "reference_camera_angular_spread_deg": angular_spread_deg(
            unique_reference_vectors
        ),

        # Per-point multi-view support.
        "fraction_points_multi_view": (
            float(np.mean(np.asarray(point_support_counts) >= 2))
            if point_support_counts else np.nan
        ),

        "median_point_view_spread_deg": percentile(
            point_view_spreads, 50
        ),

        "median_point_view_coherence": percentile(
            point_view_coherences, 50
        ),

        # Reference viewing geometry.
        "median_reference_view_angle_deg": percentile(
            reference_view_angles, 50
        ),

        "p90_reference_view_angle_deg": percentile(
            reference_view_angles, 90
        ),
    }

    return row


def print_correlations(rows):
    metrics = [
        "unique_2d_keypoints",
        "unique_3d_points",
        "duplicate_correspondences",
        "median_depth",
        "depth_iqr",
        "depth_p90",
        "camera_spread_x",
        "camera_spread_y",
        "camera_spread_z",
        "camera_linearity_ratio",
        "camera_planarity_ratio",
        "bearing_coherence",
        "unique_supporting_references",
        "mean_refs_per_3d_point",
        "median_reference_frame_offset",
        "p90_reference_frame_offset",
        "median_reference_camera_distance",
        "reference_camera_direction_coherence",
        "reference_camera_angular_spread_deg",
        "fraction_points_multi_view",
        "median_point_view_spread_deg",
        "median_point_view_coherence",
        "median_reference_view_angle_deg",
        "p90_reference_view_angle_deg",
    ]

    subsets = [
        ("ALL", rows),
        (
            "BEFORE_GAP",
            [r for r in rows if r["experiment"] == "before_gap"],
        ),
        (
            "AFTER_GAP",
            [r for r in rows if r["experiment"] == "after_gap"],
        ),
        (
            "CONTROL",
            [r for r in rows if r["experiment"] == "control"],
        ),
    ]

    print("\n" + "=" * 110)
    print("SPEARMAN CORRELATIONS WITH QUERY POSITION ERROR")
    print("=" * 110)

    for name, subset in subsets:
        print(f"\n{name} (n={len(subset)})")

        if len(subset) < 3:
            continue

        y = np.asarray(
            [r["position_error_mm"] for r in subset],
            dtype=float,
        )

        for metric in metrics:
            x = np.asarray(
                [r[metric] for r in subset],
                dtype=float,
            )

            valid = np.isfinite(x) & np.isfinite(y)

            if valid.sum() < 3 or np.std(x[valid]) == 0:
                continue

            rho, p = spearmanr(x[valid], y[valid])

            print(
                f"{metric:43s} "
                f"rho={rho:+.3f}  p={p:.4g}"
            )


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

        with (
            run_dir / "localization_results.txt_logs.pkl"
        ).open("rb") as f:
            logs = pickle.load(f)

        errors = load_errors(
            run_dir / "localization_pose_errors.csv"
        )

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
                f"pos={row['position_error_mm']:7.2f}mm "
                f"unique3D={row['unique_3d_points']:4d} "
                f"depth={row['median_depth']:.3f} "
                f"depthIQR={row['depth_iqr']:.3f} "
                f"refs={row['unique_supporting_references']:2d} "
                f"refOffset={row['median_reference_frame_offset']:.1f} "
                f"viewSpread={row['median_point_view_spread_deg']:.1f}"
            )

    if not rows:
        raise RuntimeError("No diagnostics generated.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", OUTPUT)
    print("Total queries:", len(rows))

    print_correlations(rows)


if __name__ == "__main__":
    main()
