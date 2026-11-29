#!/usr/bin/env python3

import csv
import pickle
from pathlib import Path

import numpy as np
import pycolmap


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
EXPERIMENT_ROOT = DATA / "leaveout_experiments"

EXPERIMENTS = ["before_gap", "after_gap", "control"]
RUN_NAME = "deduplicated_retrieval"


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_retrieval(path):
    references = {}

    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue

        query, reference = fields[:2]
        references.setdefault(query, set()).add(reference)

    return references


def main():
    all_rows = []

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 90)
        print(f"EXPERIMENT: {experiment}")
        print("=" * 90)

        experiment_dir = EXPERIMENT_ROOT / experiment
        run_dir = experiment_dir / RUN_NAME

        map_dir = run_dir / "reconstruction"
        logs_path = run_dir / "localization_results.txt_logs.pkl"
        retrieval_path = run_dir / "query_pairs.txt"
        errors_path = run_dir / "localization_pose_errors.csv"

        for path in [map_dir, logs_path, retrieval_path, errors_path]:
            if not path.exists():
                raise FileNotFoundError(path)

        reconstruction = pycolmap.Reconstruction(str(map_dir))

        image_id_to_name = {
            image_id: image.name
            for image_id, image in reconstruction.images.items()
        }

        with logs_path.open("rb") as f:
            logs = pickle.load(f)

        retrieval = read_retrieval(retrieval_path)
        errors = {
            row["image"]: row
            for row in read_csv(errors_path)
        }

        for query, entry in logs["loc"].items():
            if query not in errors:
                raise RuntimeError(f"Missing evaluation row for {query}")

            best = entry.get("best_cluster")

            if best is None:
                print(f"{query}: no best cluster")
                continue

            cluster = entry["log_clusters"][best]
            pnp = cluster["PnP_ret"]

            if pnp is None:
                print(f"{query}: no PnP result")
                continue

            mask = np.asarray(pnp["inlier_mask"], dtype=bool)
            point_ids = np.asarray(cluster["points3D_ids"])
            query_keypoint_indices = np.asarray(
                cluster["keypoint_index_to_db"][0]
            )

            if not (
                len(mask)
                == len(point_ids)
                == len(query_keypoint_indices)
            ):
                raise RuntimeError(
                    f"Correspondence array length mismatch for {query}: "
                    f"mask={len(mask)}, points={len(point_ids)}, "
                    f"keypoints={len(query_keypoint_indices)}"
                )

            inlier_point_ids = point_ids[mask]
            inlier_query_indices = query_keypoint_indices[mask]

            # References actually passed to this PnP cluster.
            db_names = [
                image_id_to_name[image_id]
                for image_id in cluster["db"]
                if image_id in image_id_to_name
            ]

            # Unique retrieved references and their temporal distances.
            retrieved_names = sorted(retrieval.get(query, set()))
            temporal_distances = [
                abs(frame_index(name) - frame_index(query))
                for name in retrieved_names
            ]

            # Count unique geometric evidence.
            unique_inlier_points = len(np.unique(inlier_point_ids))
            unique_inlier_query_keypoints = len(
                np.unique(inlier_query_indices)
            )

            unique_all_points = len(np.unique(point_ids))
            unique_all_query_keypoints = len(
                np.unique(query_keypoint_indices)
            )

            error = errors[query]

            row = {
                "experiment": experiment,
                "image": query,
                "query_frame": frame_index(query),
                "retrieved_references": len(retrieved_names),
                "cluster_references": len(db_names),
                "nearest_reference_frames": (
                    min(temporal_distances) if temporal_distances else ""
                ),
                "median_reference_frame_distance": (
                    float(np.median(temporal_distances))
                    if temporal_distances else ""
                ),
                "max_reference_frame_distance": (
                    max(temporal_distances) if temporal_distances else ""
                ),
                "tentative_matches": int(cluster["num_matches"]),
                "pnp_correspondences": len(point_ids),
                "unique_correspondence_3d_points": unique_all_points,
                "unique_correspondence_query_keypoints": (
                    unique_all_query_keypoints
                ),
                "pnp_inliers": int(mask.sum()),
                "unique_inlier_3d_points": unique_inlier_points,
                "unique_inlier_query_keypoints": (
                    unique_inlier_query_keypoints
                ),
                "inlier_ratio_correspondences": (
                    float(mask.mean()) if len(mask) else 0.0
                ),
                "position_error_mm": float(
                    error["position_error_mm"]
                ),
                "rotation_error_deg": float(
                    error["rotation_error_deg"]
                ),
            }

            all_rows.append(row)

            print(
                f"{query:28s} "
                f"refs={row['retrieved_references']:2d} "
                f"near={row['nearest_reference_frames']:>3} "
                f"median_dt={row['median_reference_frame_distance']:>6.1f} "
                f"matches={row['tentative_matches']:4d} "
                f"corr={row['pnp_correspondences']:4d} "
                f"inliers={row['pnp_inliers']:4d} "
                f"unique3D={row['unique_inlier_3d_points']:4d} "
                f"pos={row['position_error_mm']:7.2f}mm "
                f"rot={row['rotation_error_deg']:5.2f}deg"
            )

    output = DATA / "hloc" / "leaveout_support_diagnostics.csv"

    if not all_rows:
        raise RuntimeError("No diagnostic rows were generated.")

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=all_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 90)
    print(f"Saved: {output}")
    print(f"Total queries: {len(all_rows)}")

    print("\nCORRELATIONS ACROSS ALL QUERIES")
    print("(Spearman rank correlation)")

    from scipy.stats import spearmanr

    metrics = [
        "retrieved_references",
        "nearest_reference_frames",
        "median_reference_frame_distance",
        "tentative_matches",
        "pnp_correspondences",
        "unique_inlier_3d_points",
        "unique_inlier_query_keypoints",
        "pnp_inliers",
        "inlier_ratio_correspondences",
    ]

    errors = np.array([
        row["position_error_mm"] for row in all_rows
    ])

    for metric in metrics:
        values = np.array([
            row[metric] for row in all_rows
        ], dtype=float)

        if not np.all(np.isfinite(values)) or np.std(values) == 0:
            continue

        rho, p_value = spearmanr(values, errors)

        print(
            f"{metric:42s} "
            f"rho={rho: .3f}  p={p_value:.4g}"
        )


if __name__ == "__main__":
    main()
