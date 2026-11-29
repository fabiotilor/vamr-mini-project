#!/usr/bin/env python3

import csv
from pathlib import Path

import numpy as np

import evaluate_wp1_localization as ev


DATA = Path("data/01_peanuts_light")
HL0C = DATA / "hloc"

THRESHOLDS = [12, 6, 4]


def load_summary(path):
    with path.open() as f:
        return {
            row["image"]: row
            for row in csv.DictReader(f)
        }


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(errors):
    return {
        "median": float(np.median(errors)),
        "p90": float(np.percentile(errors, 90)),
        "mean": float(np.mean(errors)),
        "p95": float(np.percentile(errors, 95)),
        "max": float(np.max(errors)),
    }


def main():
    print("Loading timestamps and ground truth...")

    rgb_ts = np.loadtxt(ev.RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(ev.GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = ev.Rotation.from_quat(gt[:, 4:8])

    print("Loading COLMAP map poses...")

    map_names, map_centers, map_rotations_wc = (
        ev.load_colmap_poses(ev.COLMAP_IMAGES)
    )

    map_indices = np.array([
        ev.frame_index(name) for name in map_names
    ])

    map_gt_positions, _ = ev.interpolate_ground_truth(
        map_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    # Calculate the event-camera map poses once.
    map_centers_cam1 = map_centers + np.einsum(
        "nij,j->ni", map_rotations_wc, ev.t_01
    )

    map_rotations_cam1_wc = np.einsum(
        "nij,jk->nik", map_rotations_wc, ev.R_01
    )

    print(f"Map poses: {len(map_names)}")

    aggregate_rows = []

    for threshold in THRESHOLDS:
        print("\n" + "=" * 75)
        print(f"EVALUATING RANSAC THRESHOLD: {threshold} px")
        print("=" * 75)

        localization = (
            HL0C / f"localization_ransac_{threshold}px.txt"
        )

        summary_path = (
            HL0C / f"localization_ransac_{threshold}px.csv"
        )

        if not localization.exists():
            raise FileNotFoundError(localization)

        if not summary_path.exists():
            raise FileNotFoundError(summary_path)

        query_names, query_centers, query_rotations_wc = (
            ev.load_query_poses(localization)
        )

        summary = load_summary(summary_path)

        if not query_names:
            raise RuntimeError(
                f"No localized query poses for {threshold}px"
            )

        query_indices = np.array([
            ev.frame_index(name) for name in query_names
        ])

        query_gt_positions, query_gt_rotations = (
            ev.interpolate_ground_truth(
                query_indices,
                rgb_ts,
                gt_ts,
                gt_positions,
                gt_rotations,
            )
        )

        # Hypothesis A: GT represents RGB cam0.
        errors_cam0 = ev.evaluate_hypothesis(
            f"RANSAC {threshold}px: GT IS RGB CAM0",
            map_centers,
            map_rotations_wc,
            query_centers,
            query_rotations_wc,
            map_gt_positions,
            query_gt_positions,
            query_gt_rotations,
        )

        # Hypothesis B: GT represents event cam1.
        query_centers_cam1 = query_centers + np.einsum(
            "nij,j->ni", query_rotations_wc, ev.t_01
        )

        query_rotations_cam1_wc = np.einsum(
            "nij,jk->nik", query_rotations_wc, ev.R_01
        )

        errors_cam1 = ev.evaluate_hypothesis(
            f"RANSAC {threshold}px: GT IS EVENT CAM1",
            map_centers_cam1,
            map_rotations_cam1_wc,
            query_centers_cam1,
            query_rotations_cam1_wc,
            map_gt_positions,
            query_gt_positions,
            query_gt_rotations,
        )

        # Include all queries, including any PnP failures.
        all_query_names = list(summary.keys())
        localized_count = len(query_names)
        total_count = len(all_query_names)

        # Map each localized pose to its position in the result arrays.
        pose_index = {
            name: i for i, name in enumerate(query_names)
        }

        per_query_rows = []

        for name in all_query_names:
            row = summary[name]

            result = {
                "image": name,
                "localized": row["localized"],
                "num_inliers": row["num_inliers"],
                "num_matches": row["num_matches"],
                "inlier_ratio": row["inlier_ratio"],
            }

            if name in pose_index:
                i = pose_index[name]

                result.update({
                    "position_error_cam0_m": errors_cam0[0][i],
                    "rotation_error_cam0_deg": errors_cam0[1][i],
                    "position_error_cam1_m": errors_cam1[0][i],
                    "rotation_error_cam1_deg": errors_cam1[1][i],
                })
            else:
                result.update({
                    "position_error_cam0_m": "",
                    "rotation_error_cam0_deg": "",
                    "position_error_cam1_m": "",
                    "rotation_error_cam1_deg": "",
                })

            per_query_rows.append(result)

        per_query_path = (
            HL0C / f"pose_errors_ransac_{threshold}px.csv"
        )

        write_csv(per_query_path, per_query_rows)

        # Aggregate errors over successfully localized queries.
        for camera, errors in [
            ("cam0", errors_cam0),
            ("cam1", errors_cam1),
        ]:
            pos = metrics(errors[0] * 1000)
            rot = metrics(errors[1])

            aggregate_rows.append({
                "ransac_threshold_px": threshold,
                "camera_hypothesis": camera,
                "localized": localized_count,
                "total_queries": total_count,
                "localization_rate": localized_count / total_count,
                "position_median_mm": pos["median"],
                "position_p90_mm": pos["p90"],
                "position_mean_mm": pos["mean"],
                "position_p95_mm": pos["p95"],
                "position_max_mm": pos["max"],
                "rotation_median_deg": rot["median"],
                "rotation_p90_deg": rot["p90"],
                "rotation_mean_deg": rot["mean"],
                "rotation_p95_deg": rot["p95"],
                "rotation_max_deg": rot["max"],
            })

        print(f"\nLocalized: {localized_count}/{total_count}")
        print(f"Per-query results: {per_query_path}")

    aggregate_path = HL0C / "threshold_comparison.csv"
    write_csv(aggregate_path, aggregate_rows)

    print("\n" + "=" * 75)
    print("FINAL COMPARISON")
    print("=" * 75)

    for row in aggregate_rows:
        print(
            f"{row['ransac_threshold_px']:>2}px | "
            f"{row['camera_hypothesis']:>4} | "
            f"Success: {row['localized']}/{row['total_queries']} | "
            f"Position median/P90: "
            f"{row['position_median_mm']:.1f}/"
            f"{row['position_p90_mm']:.1f} mm | "
            f"Rotation median/P90: "
            f"{row['rotation_median_deg']:.2f}/"
            f"{row['rotation_p90_deg']:.2f} deg"
        )

    print(f"\nAggregate comparison saved to: {aggregate_path}")


if __name__ == "__main__":
    main()
