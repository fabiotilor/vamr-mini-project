import csv
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path("data/01_peanuts_light")
MAP = ROOT / "reconstruction_superpoint"

RGB_TIMESTAMPS = ROOT / "images_timestamps.txt"
GROUND_TRUTH = ROOT / "stamped_groundtruth.txt"

LOGS_PATH = (
    ROOT / "hloc/localization_superpoint_results.txt_logs.pkl"
)

OUTPUT = ROOT / "hloc/deduplicated_pnp_results.csv"

RANSAC_THRESHOLD = 12.0
RANDOM_SEED = 42


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def umeyama_alignment(source, target):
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


def interpolate_gt(indices, rgb_ts, gt_ts, gt_positions, gt_rotations):
    timestamps = rgb_ts[indices]

    positions = np.column_stack([
        np.interp(timestamps, gt_ts, gt_positions[:, axis])
        for axis in range(3)
    ])

    rotations = Slerp(gt_ts, gt_rotations)(timestamps).as_matrix()

    return positions, rotations


def pose_errors(ret, scale, R_align, translation, gt_position, gt_rotation):
    if ret is None:
        return None, None

    pose = ret["cam_from_world"]

    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation)

    R_wc = R_cw.T
    center = -R_wc @ t_cw

    aligned_center = scale * (R_align @ center) + translation
    position_error = np.linalg.norm(aligned_center - gt_position)

    aligned_rotation = R_align @ R_wc
    relative_rotation = gt_rotation.T @ aligned_rotation

    rotation_error = np.degrees(
        Rotation.from_matrix(relative_rotation).magnitude()
    )

    return position_error * 1000.0, rotation_error


def make_estimation_options():
    options = pycolmap.AbsolutePoseEstimationOptions()
    options.ransac.max_error = RANSAC_THRESHOLD
    options.ransac.random_seed = RANDOM_SEED
    options.ransac.num_threads = 1
    return options


def build_candidates(cluster):
    mkp_idxs = np.asarray(
        cluster["keypoint_index_to_db"][0], dtype=int
    )

    point_to_db = cluster["keypoint_index_to_db"][1]
    keypoints = np.asarray(cluster["keypoints_query"], dtype=float)

    candidates = defaultdict(lambda: defaultdict(set))
    keypoint_xy = {}

    for kp_idx, xy, (point_id, db_positions) in zip(
        mkp_idxs, keypoints, point_to_db
    ):
        kp_idx = int(kp_idx)
        point_id = int(point_id)

        keypoint_xy[kp_idx] = xy
        candidates[kp_idx][point_id].update(
            int(pos) for pos in db_positions
        )

    return candidates, keypoint_xy


def select_correspondences(
    candidates,
    keypoint_xy,
    reconstruction,
    min_support,
):
    points2D = []
    points3D = []
    selected_support = []
    tied_count = 0

    for kp_idx, point_candidates in candidates.items():
        support = {
            point_id: len(reference_positions)
            for point_id, reference_positions in point_candidates.items()
        }

        maximum = max(support.values())

        winners = [
            point_id
            for point_id, count in support.items()
            if count == maximum
        ]

        # Reject keypoints without a unique strongest 3D candidate.
        if len(winners) != 1:
            tied_count += 1
            continue

        point_id = winners[0]

        if maximum < min_support:
            continue

        if point_id not in reconstruction.points3D:
            continue

        points2D.append(keypoint_xy[kp_idx])
        points3D.append(
            reconstruction.points3D[point_id].xyz
        )
        selected_support.append(maximum)

    return (
        np.asarray(points2D, dtype=float).reshape(-1, 2),
        np.asarray(points3D, dtype=float).reshape(-1, 3),
        np.asarray(selected_support, dtype=int),
        tied_count,
    )


def evaluate_ret(
    strategy,
    name,
    ret,
    num_correspondences,
    num_matches,
    unique_keypoints,
    tied_keypoints,
    support2_count,
    gt_position,
    gt_rotation,
    alignment,
):
    scale, R_align, translation = alignment

    position_error, rotation_error = pose_errors(
        ret,
        scale,
        R_align,
        translation,
        gt_position,
        gt_rotation,
    )

    if ret is None:
        inliers = 0
        inlier_ratio = 0.0
        localized = False
    else:
        inliers = int(ret["num_inliers"])
        inlier_ratio = (
            inliers / num_correspondences
            if num_correspondences else 0.0
        )
        localized = True

    return {
        "strategy": strategy,
        "image": name,
        "localized": localized,
        "num_correspondences": num_correspondences,
        "unique_query_keypoints": unique_keypoints,
        "ambiguous_ties": tied_keypoints,
        "support_at_least_2": support2_count,
        "num_matches": num_matches,
        "num_inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "position_error_mm": position_error,
        "rotation_error_deg": rotation_error,
    }


def print_summary(rows):
    print("\n" + "=" * 100)
    print("DEDUPLICATED PNP EXPERIMENT")
    print("=" * 100)

    for strategy in [
        "original",
        "unique_strongest",
        "minimum_support_2",
    ]:
        subset = [r for r in rows if r["strategy"] == strategy]

        successful = [
            r for r in subset
            if r["localized"]
            and r["position_error_mm"] is not None
        ]

        if not successful:
            print(f"\n{strategy}: no successful poses")
            continue

        position = np.array([
            r["position_error_mm"] for r in successful
        ])

        rotation = np.array([
            r["rotation_error_deg"] for r in successful
        ])

        inliers = np.array([
            r["num_inliers"] for r in successful
        ])

        print(f"\n{strategy}")
        print(f"  Successful: {len(successful)}/{len(subset)}")
        print(
            f"  Position median: {np.median(position):.2f} mm"
        )
        print(
            f"  Position P90:    {np.percentile(position, 90):.2f} mm"
        )
        print(
            f"  Position P95:    {np.percentile(position, 95):.2f} mm"
        )
        print(
            f"  Position max:    {np.max(position):.2f} mm"
        )
        print(
            f"  Rotation median: {np.median(rotation):.3f} deg"
        )
        print(
            f"  Rotation P90:    {np.percentile(rotation, 90):.3f} deg"
        )
        print(
            f"  Rotation max:    {np.max(rotation):.3f} deg"
        )
        print(
            f"  Mean inliers:    {np.mean(inliers):.1f}"
        )


def main():
    print("Loading original HLoc logs...")
    with LOGS_PATH.open("rb") as f:
        logs = pickle.load(f)

    print("Loading SuperPoint reconstruction...")
    reconstruction = pycolmap.Reconstruction(str(MAP))

    print("Loading ground truth...")
    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = Rotation.from_quat(gt[:, 4:8])

    # Fit the same map-to-GT alignment used by the original evaluator.
    map_names = []
    map_centers = []

    for image in reconstruction.images.values():
        pose = image.cam_from_world()
        R_wc = pose.rotation.matrix().T
        t_cw = np.asarray(pose.translation)

        map_names.append(image.name)
        map_centers.append(-R_wc @ t_cw)

    map_centers = np.asarray(map_centers)
    map_indices = np.array([frame_index(n) for n in map_names])

    map_gt_positions, _ = interpolate_gt(
        map_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    alignment = umeyama_alignment(
        map_centers,
        map_gt_positions,
    )

    scale, _, _ = alignment

    print(f"Map images: {len(map_names)}")
    print(f"Map points: {len(reconstruction.points3D)}")
    print(f"Sim(3) scale: {scale:.9f}")

    query_names = list(logs["loc"].keys())
    query_indices = np.array([frame_index(n) for n in query_names])

    query_gt_positions, query_gt_rotations = interpolate_gt(
        query_indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    gt_by_name = {
        name: (position, rotation)
        for name, position, rotation in zip(
            query_names,
            query_gt_positions,
            query_gt_rotations,
        )
    }

    estimation_options = make_estimation_options()

    rows = []

    for query_number, (name, entry) in enumerate(logs["loc"].items(), 1):
        cluster = entry["log_clusters"][entry["best_cluster"]]
        original_ret = cluster["PnP_ret"]

        candidates, keypoint_xy = build_candidates(cluster)

        original_mkp_idxs = cluster["keypoint_index_to_db"][0]
        original_num_correspondences = len(original_mkp_idxs)
        original_num_matches = int(cluster["num_matches"])

        unique_query_keypoints = len(candidates)

        support2_count = sum(
            max(len(refs) for refs in point_candidates.values()) >= 2
            for point_candidates in candidates.values()
        )

        gt_position, gt_rotation = gt_by_name[name]

        # Original HLoc baseline, using its saved PnP result.
        rows.append(
            evaluate_ret(
                "original",
                name,
                original_ret,
                original_num_correspondences,
                original_num_matches,
                unique_query_keypoints,
                0,
                support2_count,
                gt_position,
                gt_rotation,
                alignment,
            )
        )

        # Both new strategies use exactly one 3D point per query keypoint.
        for strategy, min_support in [
            ("unique_strongest", 1),
            ("minimum_support_2", 2),
        ]:
            points2D, points3D, selected_support, tied_count = (
                select_correspondences(
                    candidates,
                    keypoint_xy,
                    reconstruction,
                    min_support,
                )
            )

            if len(points2D) < 4:
                ret = None
            else:
                ret = pycolmap.estimate_and_refine_absolute_pose(
                    points2D,
                    points3D,
                    original_ret["camera"],
                    estimation_options=estimation_options,
                )

            rows.append(
                evaluate_ret(
                    strategy,
                    name,
                    ret,
                    len(points2D),
                    original_num_matches,
                    unique_query_keypoints,
                    tied_count,
                    int(np.sum(selected_support >= 2)),
                    gt_position,
                    gt_rotation,
                    alignment,
                )
            )

        print(
            f"[{query_number:02d}/{len(query_names)}] {name}: "
            f"{len(candidates)} keypoints, "
            f"{unique_query_keypoints - tied_count} selected "
            f"(last strategy)"
        )

    fieldnames = list(rows[0].keys())

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print_summary(rows)

    print(f"\nDetailed results: {OUTPUT}")


if __name__ == "__main__":
    main()
