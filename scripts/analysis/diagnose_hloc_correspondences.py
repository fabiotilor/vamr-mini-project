import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path("data/01_peanuts_light")
LOG_PATH = ROOT / "hloc/known_pose_test/localization_results.txt_logs.pkl"

with LOG_PATH.open("rb") as f:
    data = pickle.load(f)

loc = data["loc"]

print("=" * 90)
print("HLOC CORRESPONDENCE CONSISTENCY")
print("=" * 90)

all_conflict_ratios = []
all_duplicate_ratios = []

for qname, query_log in loc.items():

    cluster = query_log["log_clusters"][query_log["best_cluster"]]

    point_ids = np.asarray(cluster["points3D_ids"])
    query_indices = np.asarray(cluster["keypoint_index_to_db"][0])

    pnp = cluster["PnP_ret"]
    inlier_mask = np.asarray(pnp["inlier_mask"], dtype=bool)

    if len(point_ids) != len(query_indices):
        print(f"\n{qname}: correspondence array length mismatch")
        continue

    # Number of unique 3D points assigned to each query keypoint.
    assignments = defaultdict(set)

    for qidx, pid in zip(query_indices, point_ids):
        assignments[int(qidx)].add(int(pid))

    conflicting = {
        qidx: ids
        for qidx, ids in assignments.items()
        if len(ids) > 1
    }

    total_correspondences = len(point_ids)
    unique_query_points = len(assignments)
    conflicting_query_points = len(conflicting)

    duplicate_correspondences = total_correspondences - unique_query_points

    # Count conflicting query keypoints among PnP inliers.
    inlier_assignments = defaultdict(set)

    for qidx, pid, is_inlier in zip(
        query_indices, point_ids, inlier_mask
    ):
        if is_inlier:
            inlier_assignments[int(qidx)].add(int(pid))

    conflicting_inliers = sum(
        len(ids) > 1 for ids in inlier_assignments.values()
    )

    n_inliers = int(inlier_mask.sum())

    conflict_ratio = (
        conflicting_query_points / unique_query_points
        if unique_query_points else 0
    )

    all_conflict_ratios.append(conflict_ratio)

    print(f"\n{qname}")
    print("-" * 75)
    print(f"Correspondences:              {total_correspondences}")
    print(f"Unique query keypoints:       {unique_query_points}")
    print(f"Repeated assignments:        {duplicate_correspondences}")
    print(f"Conflicting query keypoints:  {conflicting_query_points}")
    print(f"Conflict ratio:               {100*conflict_ratio:.2f}%")
    print(f"PnP inliers:                  {n_inliers}")
    print(f"Conflicting inlier keypoints: {conflicting_inliers}")

    if conflicting:
        examples = list(conflicting.items())[:3]
        print("Conflict examples:", examples)

print("\n" + "=" * 90)
print("SUMMARY")
print("=" * 90)

print(
    "Median conflicting-keypoint ratio:",
    f"{100*np.median(all_conflict_ratios):.2f}%"
)
print(
    "Maximum conflicting-keypoint ratio:",
    f"{100*np.max(all_conflict_ratios):.2f}%"
)
