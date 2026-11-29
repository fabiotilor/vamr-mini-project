from pathlib import Path
import csv

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path("data/01_peanuts_light")

COLMAP_IMAGES = ROOT / "reconstruction/calibrated/txt/images.txt"
RGB_TIMESTAMPS = ROOT / "images_timestamps.txt"
GROUND_TRUTH = ROOT / "stamped_groundtruth.txt"

LOCALIZATION = ROOT / "hloc/localization_results.txt"
SUMMARY = ROOT / "hloc/localization_summary.csv"

OUTPUT = ROOT / "hloc/query_pose_errors.csv"


# Kalibr transform from RGB cam0 to event cam1.
R_10 = np.array([
    [0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [0.001703024953250547,  0.9997299470300008, -0.023176123864880376],
    [0.014289955220253567,  0.02314946137886844,  0.9996298813149167],
])

t_10 = np.array([
    -0.00011238613157578769,
    -0.0005981481496958399,
    -0.004416681577516066,
])

R_01 = R_10.T
t_01 = -R_10.T @ t_10


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def load_colmap_poses(path):
    names = []
    centers = []
    rotations_wc = []

    for line in path.read_text().splitlines():
        fields = line.split()

        if len(fields) < 10:
            continue

        try:
            int(fields[0])
            int(fields[8])
        except ValueError:
            continue

        qw, qx, qy, qz = map(float, fields[1:5])
        t = np.array(list(map(float, fields[5:8])))

        # COLMAP stores world-to-camera rotation.
        R_cw = Rotation.from_quat(
            [qx, qy, qz, qw]
        ).as_matrix()

        R_wc = R_cw.T
        center = -R_wc @ t

        names.append(fields[9])
        centers.append(center)
        rotations_wc.append(R_wc)

    return (
        names,
        np.asarray(centers),
        np.asarray(rotations_wc),
    )


def load_query_poses(path):
    names = []
    centers = []
    rotations_wc = []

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

        names.append(name)
        centers.append(center)
        rotations_wc.append(R_wc)

    return names, np.asarray(centers), np.asarray(rotations_wc)


def umeyama_alignment(source, target):
    """Find target ~= scale * R @ source + translation."""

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

    scale = np.sum(singular_values * np.diag(correction)) / variance
    translation = mu_t - scale * R @ mu_s

    return scale, R, translation


def interpolate_ground_truth(frame_indices, rgb_ts, gt_ts,
                             gt_positions, gt_rotations):
    timestamps = rgb_ts[frame_indices]

    positions = np.column_stack([
        np.interp(timestamps, gt_ts, gt_positions[:, axis])
        for axis in range(3)
    ])

    slerp = Slerp(gt_ts, gt_rotations)
    rotations = slerp(timestamps).as_matrix()

    return positions, rotations


def report(name, errors, unit):
    print(f"\n{name}")
    print(f"  Mean:   {np.mean(errors):.4f} {unit}")
    print(f"  Median: {np.median(errors):.4f} {unit}")
    print(f"  P90:    {np.percentile(errors, 90):.4f} {unit}")
    print(f"  P95:    {np.percentile(errors, 95):.4f} {unit}")
    print(f"  Max:    {np.max(errors):.4f} {unit}")


def evaluate_hypothesis(
    name,
    map_centers,
    map_rotations_wc,
    query_centers,
    query_rotations_wc,
    map_gt_positions,
    query_gt_positions,
    query_gt_rotations,
):
    # Fit alignment exclusively on map poses.
    scale, R_align, translation = umeyama_alignment(
        map_centers,
        map_gt_positions,
    )

    # Transform query camera centres into the GT world frame.
    aligned_query_centers = (
        scale * (R_align @ query_centers.T)
    ).T + translation

    position_errors = np.linalg.norm(
        aligned_query_centers - query_gt_positions,
        axis=1,
    )

    # Convert query camera orientations into the GT world frame.
    predicted_rotations = np.einsum(
        "ij,njk->nik",
        R_align,
        query_rotations_wc,
    )

    relative_rotations = np.einsum(
        "nij,njk->nik",
        query_gt_rotations.transpose(0, 2, 1),
        predicted_rotations,
    )

    rotation_errors = np.degrees(
        Rotation.from_matrix(relative_rotations).magnitude()
    )

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)
    print(f"Map poses used for alignment: {len(map_centers)}")
    print(f"Query poses evaluated: {len(query_centers)}")
    print(f"Sim(3) scale: {scale:.6f}")

    # Map errors are in-sample and are only a sanity check.
    aligned_map_centers = (
        scale * (R_align @ map_centers.T)
    ).T + translation

    map_errors = np.linalg.norm(
        aligned_map_centers - map_gt_positions,
        axis=1,
    )

    print(
        "Map alignment median error (in-sample): "
        f"{np.median(map_errors) * 1000:.2f} mm"
    )

    report("QUERY POSITION ERROR", position_errors * 1000, "mm")
    report("QUERY ROTATION ERROR", rotation_errors, "degrees")

    return position_errors, rotation_errors


def main():
    # Load timestamps and ground truth.
    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]

    gt_rotations = Rotation.from_quat(
        gt[:, 4:8]
    )

    # Load map and query poses.
    map_names, map_centers, map_rotations_wc = load_colmap_poses(
        COLMAP_IMAGES
    )

    query_names, query_centers, query_rotations_wc = load_query_poses(
        LOCALIZATION
    )

    print(f"Loaded map poses: {len(map_names)}")
    print(f"Loaded localized query poses: {len(query_names)}")

    # Ground-truth poses at map timestamps.
    map_indices = np.array([frame_index(n) for n in map_names])

    map_gt_positions, _ = interpolate_ground_truth(
        map_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    # Ground-truth poses at query timestamps.
    query_indices = np.array([frame_index(n) for n in query_names])

    query_gt_positions, query_gt_rotations = interpolate_ground_truth(
        query_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    # Hypothesis A: GT represents RGB cam0.
    errors_cam0 = evaluate_hypothesis(
        "HYPOTHESIS A: GROUND TRUTH IS RGB CAM0",
        map_centers,
        map_rotations_wc,
        query_centers,
        query_rotations_wc,
        map_gt_positions,
        query_gt_positions,
        query_gt_rotations,
    )

    # Hypothesis B: GT represents event cam1.
    # Transform both map and query poses using calibrated extrinsics.
    map_centers_cam1 = map_centers + np.einsum(
        "nij,j->ni", map_rotations_wc, t_01
    )

    map_rotations_cam1_wc = np.einsum(
        "nij,jk->nik", map_rotations_wc, R_01
    )

    query_centers_cam1 = query_centers + np.einsum(
        "nij,j->ni", query_rotations_wc, t_01
    )

    query_rotations_cam1_wc = np.einsum(
        "nij,jk->nik", query_rotations_wc, R_01
    )

    errors_cam1 = evaluate_hypothesis(
        "HYPOTHESIS B: GROUND TRUTH IS EVENT CAM1",
        map_centers_cam1,
        map_rotations_cam1_wc,
        query_centers_cam1,
        query_rotations_cam1_wc,
        map_gt_positions,
        query_gt_positions,
        query_gt_rotations,
    )

    # Save per-query results for both hypotheses.
    with SUMMARY.open() as f:
        summary = {
            row["image"]: row
            for row in csv.DictReader(f)
        }

    with OUTPUT.open("w", newline="") as f:
        fields = [
            "image",
            "num_inliers",
            "position_error_cam0_m",
            "rotation_error_cam0_deg",
            "position_error_cam1_m",
            "rotation_error_cam1_deg",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for i, name in enumerate(query_names):
            writer.writerow({
                "image": name,
                "num_inliers": summary[name]["num_inliers"],
                "position_error_cam0_m": errors_cam0[0][i],
                "rotation_error_cam0_deg": errors_cam0[1][i],
                "position_error_cam1_m": errors_cam1[0][i],
                "rotation_error_cam1_deg": errors_cam1[1][i],
            })

    print("\nPer-query errors saved to:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
