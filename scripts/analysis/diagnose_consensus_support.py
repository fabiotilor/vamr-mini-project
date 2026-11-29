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

print(
    f"{'QUERY':28s} {'TOTAL KP':>9s} {'UNIQUE MAX':>11s} "
    f"{'TIED':>7s} {'SUPPORT>=2':>11s} {'SUPPORT=1':>10s}"
)
print("-" * 85)

for qname, entry in logs["loc"].items():
    cluster = entry["log_clusters"][entry["best_cluster"]]
    mkp_idxs, point_to_db = cluster["keypoint_index_to_db"]

    candidates = defaultdict(lambda: defaultdict(set))

    for kp_idx, (point_id, db_positions) in zip(mkp_idxs, point_to_db):
        candidates[int(kp_idx)][int(point_id)].update(
            int(pos) for pos in db_positions
        )

    unique_max = 0
    tied = 0
    support_2 = 0
    support_1 = 0

    for points in candidates.values():
        support_counts = [len(refs) for refs in points.values()]
        maximum = max(support_counts)

        winners = sum(s == maximum for s in support_counts)

        if winners > 1:
            tied += 1
            continue

        unique_max += 1

        if maximum >= 2:
            support_2 += 1
        else:
            support_1 += 1

    print(
        f"{qname:28s} {len(candidates):9d} {unique_max:11d} "
        f"{tied:7d} {support_2:11d} {support_1:10d}"
    )
