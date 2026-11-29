#!/usr/bin/env python3

import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
HLOC_DIR = DATA / "hloc"
EXPERIMENT_ROOT = DATA / "leaveout_experiments"

FEATURES = HLOC_DIR / "map_superpoint.h5"
MATCHES = HLOC_DIR / "map_matches_superpoint_lightglue.h5"
MASTER_QUERIES = HLOC_DIR / "queries_with_intrinsics.txt"

RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

EXPERIMENTS = ["before_gap", "after_gap", "control"]
RANSAC_THRESHOLD = 12.0


sys.path.insert(0, str(ROOT / "hloc"))
from hloc import localize_sfm


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def umeyama_alignment(source, target):
    """Fit a similarity transform mapping source points to target points."""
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

    scale = (
        np.sum(singular_values * np.diag(correction)) / variance
    )

    translation = mu_t - scale * R @ mu_s

    return scale, R, translation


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

    return (
        names,
        np.asarray(centers),
        np.asarray(rotations_wc),
        reconstruction,
    )


def load_query_poses(path):
    poses = {}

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

        poses[name] = {
            "center": center,
            "rotation_wc": R_wc,
        }

    return poses


def interpolate_gt(
    indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
):
    timestamps = rgb_ts[indices]

    positions = np.column_stack([
        np.interp(
            timestamps,
            gt_ts,
            gt_positions[:, axis],
        )
        for axis in range(3)
    ])

    rotations = Slerp(
        gt_ts,
        gt_rotations,
    )(timestamps).as_matrix()

    return positions, rotations


def read_query_names(path):
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def create_query_file(heldout_names, destination):
    """
    These images were originally map images, so they are absent from
    the original query list. Reuse the exact camera calibration from
    that list and assign it to each held-out image.
    """

    master_lines = [
        line.strip()
        for line in MASTER_QUERIES.read_text().splitlines()
        if line.strip()
    ]

    if not master_lines:
        raise RuntimeError("Master query file is empty.")

    calibration_fields = master_lines[0].split()[1:]

    if len(calibration_fields) != 11:
        raise RuntimeError(
            f"Unexpected camera calibration field count: "
            f"{len(calibration_fields)}"
        )

    calibration = " ".join(calibration_fields)

    lines = [
        f"{name} {calibration}\n"
        for name in heldout_names
    ]

    destination.write_text("".join(lines))

    print(f"Created query file: {destination}")
    print(f"Queries: {len(lines)}")
    print(f"Camera model: {calibration_fields[0]}")


def validate_retrieval(experiment_dir, query_names, retained_names):
    retrieval = experiment_dir / "query_pairs.txt"

    query_set = set(query_names)
    retained_set = set(retained_names)

    counts = {name: 0 for name in query_names}

    for line in retrieval.read_text().splitlines():
        fields = line.split()

        if len(fields) < 2:
            continue

        query, reference = fields[:2]

        if query not in query_set:
            raise RuntimeError(
                f"Unexpected query in retrieval file: {query}"
            )

        if reference not in retained_set:
            raise RuntimeError(
                f"Reference is not in retained map: {reference}"
            )

        counts[query] += 1

    missing = [
        name for name, count in counts.items()
        if count == 0
    ]

    if missing:
        raise RuntimeError(
            f"Queries without retained references: {missing}"
        )

    return counts


def create_summary(logs, query_names, output_path):
    rows = []

    for name in query_names:
        entry = logs["loc"].get(name)

        localized = False
        inliers = 0
        num_matches = 0
        best_cluster = None

        if entry is not None:
            best_cluster = entry.get("best_cluster")

            if best_cluster is not None:
                cluster = entry["log_clusters"][best_cluster]
                pnp = cluster["PnP_ret"]

                if pnp is not None:
                    localized = True
                    inliers = int(pnp["num_inliers"])

                num_matches = int(cluster["num_matches"])

        rows.append({
            "image": name,
            "localized": localized,
            "num_inliers": inliers,
            "num_matches": num_matches,
            "inlier_ratio": (
                inliers / num_matches if num_matches else 0.0
            ),
            "best_cluster": best_cluster,
        })

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def evaluate_experiment(
    experiment_dir,
    query_names,
    summary_rows,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
):
    map_dir = experiment_dir / "reconstruction"
    results_path = experiment_dir / "localization_results.txt"

    map_names, map_centers, _, reconstruction = load_map_poses(
        map_dir
    )

    map_indices = np.array([
        frame_index(name) for name in map_names
    ])

    map_gt_positions, _ = interpolate_gt(
        map_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    # IMPORTANT:
    # Alignment uses only retained map images.
    # No held-out query poses are used to fit Sim(3).
    scale, R_align, translation = umeyama_alignment(
        map_centers,
        map_gt_positions,
    )

    aligned_map_centers = (
        scale * (R_align @ map_centers.T)
    ).T + translation

    map_position_errors = np.linalg.norm(
        aligned_map_centers - map_gt_positions,
        axis=1,
    )

    query_poses = load_query_poses(results_path)

    query_indices = np.array([
        frame_index(name) for name in query_names
    ])

    query_gt_positions, query_gt_rotations = interpolate_gt(
        query_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    summary_by_name = {
        row["image"]: row for row in summary_rows
    }

    rows = []

    for i, name in enumerate(query_names):
        summary = summary_by_name[name]
        pose = query_poses.get(name)

        position_error_mm = float("nan")
        rotation_error_deg = float("nan")

        if pose is not None:
            aligned_center = (
                scale * (R_align @ pose["center"])
                + translation
            )

            position_error_mm = (
                np.linalg.norm(
                    aligned_center - query_gt_positions[i]
                ) * 1000
            )

            aligned_rotation = (
                R_align @ pose["rotation_wc"]
            )

            relative_rotation = (
                query_gt_rotations[i].T @ aligned_rotation
            )

            rotation_error_deg = np.degrees(
                Rotation.from_matrix(
                    relative_rotation
                ).magnitude()
            )

        rows.append({
            "image": name,
            "localized": summary["localized"],
            "num_inliers": summary["num_inliers"],
            "num_matches": summary["num_matches"],
            "inlier_ratio": summary["inlier_ratio"],
            "position_error_mm": position_error_mm,
            "rotation_error_deg": rotation_error_deg,
        })

    output_path = (
        experiment_dir / "localization_pose_errors.csv"
    )

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    localized = [
        row for row in rows
        if row["localized"]
        and np.isfinite(row["position_error_mm"])
        and np.isfinite(row["rotation_error_deg"])
    ]

    print("\n" + "-" * 70)
    print(f"EVALUATION: {experiment_dir.name}")
    print("-" * 70)

    print(f"Map images: {len(map_names)}")
    print(f"Map 3D points: {reconstruction.num_points3D()}")
    print(f"Sim(3) scale: {scale:.9f}")

    print("\nMap alignment:")
    print(
        f"  Position median: "
        f"{np.median(map_position_errors) * 1000:.3f} mm"
    )
    print(
        f"  Position P90: "
        f"{np.percentile(map_position_errors, 90) * 1000:.3f} mm"
    )

    print("\nLocalization:")
    print(f"  Queries: {len(rows)}")
    print(f"  Successful PnP: {len(localized)}/{len(rows)}")

    if localized:
        pos = np.array([
            row["position_error_mm"] for row in localized
        ])

        rot = np.array([
            row["rotation_error_deg"] for row in localized
        ])

        print("\n  Position error:")
        print(f"    Median: {np.median(pos):.3f} mm")
        print(f"    Mean:   {np.mean(pos):.3f} mm")
        print(f"    P90:    {np.percentile(pos, 90):.3f} mm")
        print(f"    P95:    {np.percentile(pos, 95):.3f} mm")
        print(f"    Max:    {np.max(pos):.3f} mm")

        print("\n  Rotation error:")
        print(f"    Median: {np.median(rot):.3f} deg")
        print(f"    Mean:   {np.mean(rot):.3f} deg")
        print(f"    P90:    {np.percentile(rot, 90):.3f} deg")
        print(f"    P95:    {np.percentile(rot, 95):.3f} deg")
        print(f"    Max:    {np.max(rot):.3f} deg")

    print(f"\nSaved: {output_path}")

    return rows


def main():
    required = [
        FEATURES,
        MATCHES,
        MASTER_QUERIES,
        RGB_TIMESTAMPS,
        GROUND_TRUTH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    print("Loading ground truth...")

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

    for label in EXPERIMENTS:
        print("\n" + "=" * 75)
        print(f"EXPERIMENT: {label}")
        print("=" * 75)

        experiment_dir = EXPERIMENT_ROOT / label

        map_dir = experiment_dir / "reconstruction"
        heldout_file = experiment_dir / "heldout_images.txt"
        retained_file = experiment_dir / "retained_images.txt"
        retrieval = experiment_dir / "query_pairs.txt"

        for path in [
            map_dir / "cameras.bin",
            map_dir / "images.bin",
            map_dir / "points3D.bin",
            heldout_file,
            retained_file,
            retrieval,
        ]:
            if not path.exists():
                raise FileNotFoundError(path)

        query_names = read_query_names(heldout_file)
        retained_names = read_query_names(retained_file)

        retrieval_counts = validate_retrieval(
            experiment_dir,
            query_names,
            retained_names,
        )

        print(f"Held-out queries: {len(query_names)}")
        print(f"Retained map images: {len(retained_names)}")
        print(
            "Retained references per query: "
            f"min={min(retrieval_counts.values())}, "
            f"median={np.median(list(retrieval_counts.values())):.1f}, "
            f"max={max(retrieval_counts.values())}"
        )

        query_file = experiment_dir / "queries_with_intrinsics.txt"

        create_query_file(
            query_names,
            query_file,
        )

        results_path = (
            experiment_dir / "localization_results.txt"
        )

        logs_path = Path(str(results_path) + "_logs.pkl")
        summary_path = (
            experiment_dir / "localization_summary.csv"
        )

        # Avoid accidentally overwriting previous experimental results.
        if results_path.exists() or logs_path.exists():
            raise FileExistsError(
                f"Localization output already exists in {experiment_dir}. "
                "Move or rename the previous outputs before rerunning."
            )

        reconstruction = pycolmap.Reconstruction(str(map_dir))

        print(f"Registered reference images: {len(reconstruction.images)}")
        print(f"Reference 3D points: {reconstruction.num_points3D()}")

        print(
            f"\nRunning HLoc localization "
            f"(RANSAC threshold {RANSAC_THRESHOLD}px)..."
        )

        localize_sfm.main(
            map_dir,
            query_file,
            retrieval,
            FEATURES,
            MATCHES,
            results_path,
            ransac_thresh=RANSAC_THRESHOLD,
            covisibility_clustering=True,
        )

        if not logs_path.exists():
            raise RuntimeError(
                f"HLoc did not produce expected logs: {logs_path}"
            )

        with logs_path.open("rb") as f:
            logs = pickle.load(f)

        summary_rows = create_summary(
            logs,
            query_names,
            summary_path,
        )

        successes = sum(
            row["localized"] for row in summary_rows
        )

        print("\nLocalization summary:")
        print(f"  Queries: {len(query_names)}")
        print(f"  Successful PnP: {successes}/{len(query_names)}")
        print(
            f"  Localization rate: "
            f"{100 * successes / len(query_names):.2f}%"
        )

        evaluate_experiment(
            experiment_dir,
            query_names,
            summary_rows,
            rgb_ts,
            gt_ts,
            gt_positions,
            gt_rotations,
        )

        print("\nOutput files:")
        print(f"  {results_path}")
        print(f"  {logs_path}")
        print(f"  {summary_path}")
        print(f"  {experiment_dir / 'localization_pose_errors.csv'}")


if __name__ == "__main__":
    main()
