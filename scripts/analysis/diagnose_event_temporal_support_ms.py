import pickle
import numpy as np
import re
import pycolmap
from pathlib import Path

ROOT = Path("data/01_peanuts_light")
OUTPUT = ROOT / "event_feature_test/localization_common"

rec = pycolmap.Reconstruction(
    str(ROOT / "reconstruction_superpoint_common")
)

timestamps = np.loadtxt(
    ROOT / "images_timestamps.txt",
    dtype=np.int64,
)

with open(OUTPUT / "event_localization_results.txt_logs.pkl", "rb") as f:
    logs = pickle.load(f)


def frame_number(name):
    match = re.search(r"(?:frame_|(?:count|time)_)(\d+)", str(name))
    if match is None:
        raise ValueError(f"Cannot extract frame number from {name}")
    return int(match.group(1))


def summarize(name, entry):
    cluster = entry["log_clusters"][entry["best_cluster"]]

    associations = cluster["keypoint_index_to_db"][1]
    db_ids = cluster["db"]

    db_names = [
        rec.images[int(image_id)].name
        for image_id in db_ids
    ]

    query_frame = frame_number(name)
    query_timestamp = timestamps[query_frame]

    inliers = np.asarray(
        cluster["PnP_ret"]["inlier_mask"], dtype=bool
    )

    nearest_distances = []
    all_reference_distances = []
    inlier_reference_distances = []

    for j, (point3D_id, db_indices) in enumerate(associations):
        distances = [
            abs(
                timestamps[frame_number(db_names[i])]
                - query_timestamp
            ) / 1000.0
            for i in set(db_indices)
        ]

        if not distances:
            raise ValueError("Correspondence has no reference support")

        nearest_distances.append(min(distances))
        all_reference_distances.extend(distances)

        if inliers[j]:
            inlier_reference_distances.extend(distances)

    nearest_distances = np.asarray(nearest_distances)
    inlier_nearest = nearest_distances[inliers]

    print("\n" + "=" * 78)
    print(name, f"(query timestamp {query_timestamp})")
    print("=" * 78)

    print(f"Correspondences: {len(nearest_distances)}")
    print(f"PnP inliers:     {inliers.sum()}")

    print("\nNearest supporting reference per correspondence:")
    print(
        f"  All:     median={np.median(nearest_distances):.2f} ms, "
        f"P90={np.percentile(nearest_distances, 90):.2f} ms"
    )
    print(
        f"  Inliers: median={np.median(inlier_nearest):.2f} ms, "
        f"P90={np.percentile(inlier_nearest, 90):.2f} ms"
    )

    print("\nCorrespondences with at least one reference within:")

    for window in [50, 100, 250, 500, 1000, 2000, 5000]:
        all_fraction = np.mean(nearest_distances <= window)
        inlier_fraction = np.mean(inlier_nearest <= window)

        print(
            f"  ±{window:4d} ms: "
            f"all={all_fraction*100:6.2f}% | "
            f"inliers={inlier_fraction*100:6.2f}%"
        )

    all_ref = np.asarray(all_reference_distances)
    inlier_ref = np.asarray(inlier_reference_distances)

    print("\nAll reference observations within:")
    for window in [100, 250, 500, 1000, 2000]:
        print(
            f"  ±{window:4d} ms: "
            f"all={np.mean(all_ref <= window)*100:6.2f}% | "
            f"inliers={np.mean(inlier_ref <= window)*100:6.2f}%"
        )


for name, entry in logs["loc"].items():
    summarize(name, entry)
