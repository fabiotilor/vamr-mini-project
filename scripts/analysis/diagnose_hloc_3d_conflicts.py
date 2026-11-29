import pickle
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import numpy as np
import pycolmap

ROOT = Path("data/01_peanuts_light")
LOG_PATH = ROOT / "hloc/known_pose_test/localization_results.txt_logs.pkl"
MODEL_PATH = ROOT / "reconstruction/calibrated/sparse/1"

with LOG_PATH.open("rb") as f:
    data = pickle.load(f)

logs = data["loc"]
rec = pycolmap.Reconstruction(str(MODEL_PATH))

# Convert COLMAP point IDs to 3D coordinates.
xyz = {
    int(pid): np.asarray(point.xyz, dtype=np.float64)
    for pid, point in rec.points3D.items()
}

all_distances = []
inlier_distances = []

def summarize_distances(values, label):
    values = np.asarray(values, dtype=float)

    print(f"\n{label}")
    print("-" * 65)

    if len(values) == 0:
        print("No distances.")
        return

    print("Number of point pairs:", len(values))
    print(f"Median distance: {np.median(values):.6f} m")
    print(f"P90 distance:    {np.percentile(values, 90):.6f} m")
    print(f"Maximum:         {np.max(values):.6f} m")

    for threshold in [0.001, 0.01, 0.05, 0.10, 0.50, 1.0]:
        fraction = np.mean(values < threshold)
        print(f"Below {threshold:6.3f} m: {100*fraction:6.2f}%")

print("=" * 85)
print("3D DISTANCES BETWEEN CONFLICTING HLOC ASSIGNMENTS")
print("=" * 85)

for qname, query_log in logs.items():
    cluster = query_log["log_clusters"][query_log["best_cluster"]]

    point_ids = np.asarray(cluster["points3D_ids"], dtype=np.int64)
    query_indices = np.asarray(cluster["keypoint_index_to_db"][0])
    inlier_mask = np.asarray(
        cluster["PnP_ret"]["inlier_mask"], dtype=bool
    )

    assignments = defaultdict(list)
    inlier_assignments = defaultdict(list)

    for qidx, pid, is_inlier in zip(
        query_indices, point_ids, inlier_mask
    ):
        assignments[int(qidx)].append(int(pid))

        if is_inlier:
            inlier_assignments[int(qidx)].append(int(pid))

    query_distances = []
    query_inlier_distances = []

    for groups, destination in [
        (assignments, query_distances),
        (inlier_assignments, query_inlier_distances),
    ]:
        for ids in groups.values():
            unique_ids = sorted(set(ids))

            if len(unique_ids) < 2:
                continue

            for a, b in combinations(unique_ids, 2):
                if a in xyz and b in xyz:
                    distance = np.linalg.norm(xyz[a] - xyz[b])
                    destination.append(distance)

    all_distances.extend(query_distances)
    inlier_distances.extend(query_inlier_distances)

    if query_distances:
        print(
            f"{qname:<30} "
            f"all pairs: {len(query_distances):5d}, "
            f"median: {np.median(query_distances):8.4f} m, "
            f"inlier pairs: {len(query_inlier_distances):4d}"
        )

summarize_distances(all_distances, "ALL CONFLICTING ASSIGNMENTS")
summarize_distances(inlier_distances, "CONFLICTING ASSIGNMENTS AMONG PNP INLIERS")
