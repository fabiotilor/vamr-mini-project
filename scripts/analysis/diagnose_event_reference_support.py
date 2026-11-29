import pickle
import numpy as np
import pycolmap
from collections import Counter
from pathlib import Path

ROOT = Path("data/01_peanuts_light")
OUTPUT = ROOT / "event_feature_test/localization_common"

rec = pycolmap.Reconstruction(
    str(ROOT / "reconstruction_superpoint_common")
)

with open(OUTPUT / "event_localization_results.txt_logs.pkl", "rb") as f:
    logs = pickle.load(f)


def summarize(name, entry):
    cluster = entry["log_clusters"][entry["best_cluster"]]

    mkp_idxs, associations = cluster["keypoint_index_to_db"]
    inlier_mask = np.asarray(
        cluster["PnP_ret"]["inlier_mask"], dtype=bool
    )

    mkp_idxs = np.asarray(mkp_idxs, dtype=int)

    assert len(mkp_idxs) == len(associations)
    assert len(mkp_idxs) == len(inlier_mask)

    db_ids = cluster["db"]
    db_names = {
        i: rec.images[int(image_id)].name
        for i, image_id in enumerate(db_ids)
    }

    all_support = Counter()
    inlier_support = Counter()
    support_per_correspondence = []

    for j, (point3D_id, db_indices) in enumerate(associations):
        db_indices = set(db_indices)
        support_per_correspondence.append(len(db_indices))

        for db_idx in db_indices:
            all_support[db_idx] += 1

            if inlier_mask[j]:
                inlier_support[db_idx] += 1

    support_per_correspondence = np.asarray(
        support_per_correspondence
    )

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    print(f"PnP correspondences: {len(mkp_idxs)}")
    print(f"PnP inliers:         {inlier_mask.sum()}")
    print(f"Retrieved RGB images: {len(db_ids)}")
    print(f"Images supporting at least one correspondence: {len(all_support)}")
    print(f"Images supporting at least one PnP inlier:     {len(inlier_support)}")

    print("\nReference support per correspondence:")
    print(f"  Mean:   {support_per_correspondence.mean():.2f}")
    print(f"  Median: {np.median(support_per_correspondence):.1f}")
    print(f"  Max:    {support_per_correspondence.max()}")

    print("\nTop 15 RGB references by total correspondence support:")

    for db_idx, count in all_support.most_common(15):
        print(
            f"  {db_names[db_idx]:20s} "
            f"all={count:5d} "
            f"inliers={inlier_support.get(db_idx, 0):4d}"
        )

    print("\nTop 15 RGB references by PnP inlier support:")

    for db_idx, count in inlier_support.most_common(15):
        print(
            f"  {db_names[db_idx]:20s} "
            f"inliers={count:4d}"
        )

    inlier_support_counts = support_per_correspondence[inlier_mask]

    print("\nReference support of PnP inliers:")
    print(f"  Mean:   {inlier_support_counts.mean():.2f}")
    print(f"  Median: {np.median(inlier_support_counts):.1f}")
    print(f"  1 ref:  {np.sum(inlier_support_counts == 1)}")
    print(f"  2+ refs: {np.sum(inlier_support_counts >= 2)}")
    print(f"  3+ refs: {np.sum(inlier_support_counts >= 3)}")


for name, entry in logs["loc"].items():
    summarize(name, entry)
