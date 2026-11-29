import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

path = Path(
    "data/01_peanuts_light/hloc/"
    "localization_superpoint_results.txt_logs.pkl"
)

with path.open("rb") as f:
    logs = pickle.load(f)

print(f"{'QUERY':28s} {'QUERY KPS':>10s} {'MULTI-3D':>10s} {'MAX CAND.':>10s} {'INLIER MULTI':>13s}")
print("-" * 78)

for qname, entry in logs["loc"].items():
    cluster = entry["log_clusters"][entry["best_cluster"]]
    ret = cluster["PnP_ret"]

    if ret is None:
        continue

    mkp_idxs, point_to_db = cluster["keypoint_index_to_db"]
    mask = np.asarray(ret["inlier_mask"], dtype=bool)

    candidates = defaultdict(lambda: defaultdict(set))

    for kp_idx, (point_id, db_positions) in zip(mkp_idxs, point_to_db):
        candidates[int(kp_idx)][int(point_id)].update(
            int(pos) for pos in db_positions
        )

    multi = {
        kp for kp, points in candidates.items()
        if len(points) > 1
    }

    inlier_kps = set(np.asarray(mkp_idxs)[mask].astype(int))
    max_candidates = max(
        (len(points) for points in candidates.values()),
        default=0
    )

    print(
        f"{qname:28s} {len(candidates):10d} "
        f"{len(multi):10d} {max_candidates:10d} "
        f"{len(multi & inlier_kps):13d}"
    )

print("\n===== FRAME 1587: AMBIGUOUS QUERY KEYPOINTS =====")

entry = logs["loc"]["frame_0000001587.png"]
cluster = entry["log_clusters"][entry["best_cluster"]]
mkp_idxs, point_to_db = cluster["keypoint_index_to_db"]

candidates = defaultdict(lambda: defaultdict(set))

for kp_idx, (point_id, db_positions) in zip(mkp_idxs, point_to_db):
    candidates[int(kp_idx)][int(point_id)].update(
        int(pos) for pos in db_positions
    )

for kp, points in sorted(candidates.items()):
    if len(points) > 1:
        print(
            f"Keypoint {kp}: "
            f"{[(pid, len(refs)) for pid, refs in points.items()]}"
        )
