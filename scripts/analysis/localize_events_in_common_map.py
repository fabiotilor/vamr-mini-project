#!/usr/bin/env python3

import csv
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"

sys.path.insert(0, str(ROOT / "hloc"))

from hloc import localize_sfm, match_features


# ---------------------------------------------------------------------
# Input paths
# ---------------------------------------------------------------------

REFERENCE_SFM = DATA / "reconstruction_superpoint_common"

MAP_FEATURES = DATA / "hloc/map_superpoint.h5"

QUERY_FEATURES = (
    DATA / "event_feature_test/features.h5"
)

EVENT_IMAGES = (
    DATA / "event_feature_test/images"
)

OUTPUT = (
    DATA / "event_feature_test/localization_common"
)

MATCHES = OUTPUT / "event_to_map_matches.h5"
PAIRS = OUTPUT / "event_to_map_pairs.txt"
QUERIES = OUTPUT / "event_queries_with_intrinsics.txt"
RESULTS = OUTPUT / "event_localization_results.txt"

# Event camera calibration from eds_calib.yaml.
# Camera model: OPENCV
# Parameter order: fx, fy, cx, cy, k1, k2, p1, p2

EVENT_CAMERA_PARAMS = [
    560.8520948927032,
    560.6295819972383,
    313.00733235019237,
    217.32858679842997,
    -0.09776467241921379,
    0.2143738428636279,
    -0.004710710105172864,
    -0.004215916089401789,
]

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

QUERY_NAMES = [
    "count_0500.png",
    "time_0500.png",
    "count_1770.png",
    "time_1770.png",
]


def check_inputs():
    required = [
        REFERENCE_SFM / "cameras.bin",
        REFERENCE_SFM / "images.bin",
        REFERENCE_SFM / "points3D.bin",
        MAP_FEATURES,
        QUERY_FEATURES,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    for name in QUERY_NAMES:
        image_path = EVENT_IMAGES / name
        if not image_path.exists():
            raise FileNotFoundError(image_path)


def load_reconstruction():
    reconstruction = pycolmap.Reconstruction(str(REFERENCE_SFM))

    print(f"Registered map images: {len(reconstruction.images)}")
    print(f"Map 3D points: {reconstruction.num_points3D()}")

    return reconstruction


def load_feature_names(path):
    with h5py.File(path, "r") as f:
        return set(f.keys())


def create_query_file():
    params = " ".join(f"{x:.12g}" for x in EVENT_CAMERA_PARAMS)

    with QUERIES.open("w") as f:
        for name in QUERY_NAMES:
            f.write(
                f"{name} OPENCV "
                f"{IMAGE_WIDTH} {IMAGE_HEIGHT} "
                f"{params}\n"
            )


def create_pairs(reconstruction, map_feature_names, query_feature_names):
    map_names = sorted(
        image.name
        for image in reconstruction.images.values()
    )

    missing_map_features = [
        name for name in map_names
        if name not in map_feature_names
    ]

    if missing_map_features:
        raise RuntimeError(
            "Some common-map images have no stored SuperPoint features. "
            f"First missing names: {missing_map_features[:10]}"
        )

    missing_queries = [
        name for name in QUERY_NAMES
        if name not in query_feature_names
    ]

    if missing_queries:
        raise RuntimeError(
            f"Event query features missing from HDF5: {missing_queries}"
        )

    # HLoc parse_retrieval expects exactly one query-reference pair per line.
    with PAIRS.open("w") as f:
        for query in QUERY_NAMES:
            for reference in map_names:
                f.write(f"{query} {reference}\n")

    total_pairs = len(map_names) * len(QUERY_NAMES)

    print(f"Reference images used: {len(map_names)}")
    print(f"Event queries: {len(QUERY_NAMES)}")
    print(f"Total image pairs: {total_pairs}")

    return map_names


def run_matching():
    print("\n" + "=" * 75)
    print("EVENT-TO-MAP FEATURE MATCHING")
    print("=" * 75)

    matcher_conf = match_features.confs["superpoint+lightglue"]

    print(f"Matcher: {matcher_conf}")
    print(f"Query features: {QUERY_FEATURES}")
    print(f"Reference features: {MAP_FEATURES}")
    print(f"Pairs: {PAIRS}")

    match_features.main(
        matcher_conf,
        PAIRS,
        QUERY_FEATURES,
        matches=MATCHES,
        features_ref=MAP_FEATURES,
        overwrite=True,
    )

    print(f"\nMatches saved to: {MATCHES}")


def run_localization():
    print("\n" + "=" * 75)
    print("EVENT-CAMERA LOCALIZATION")
    print("=" * 75)

    localize_sfm.main(
        REFERENCE_SFM,
        QUERIES,
        PAIRS,
        QUERY_FEATURES,
        MATCHES,
        RESULTS,
        ransac_thresh=12.0,
        covisibility_clustering=True,
    )

    print(f"\nPose results: {RESULTS}")


def summarize_results():
    logs_path = Path(str(RESULTS) + "_logs.pkl")

    with logs_path.open("rb") as f:
        logs = pickle.load(f)

    rows = []

    for name in QUERY_NAMES:
        entry = logs["loc"].get(name)

        localized = False
        inliers = 0
        num_matches = 0
        cluster_count = 0

        if entry is not None:
            clusters = entry.get("log_clusters", [])
            cluster_count = len(clusters)

            best_cluster = entry.get("best_cluster")

            if best_cluster is not None:
                cluster_log = clusters[best_cluster]
                pnp = cluster_log["PnP_ret"]

                num_matches = int(cluster_log["num_matches"])

                if pnp is not None:
                    localized = True
                    inliers = int(pnp["num_inliers"])

        rows.append({
            "query": name,
            "localized": localized,
            "num_matches": num_matches,
            "num_inliers": inliers,
            "inlier_ratio": (
                inliers / num_matches if num_matches else 0.0
            ),
            "covisibility_clusters": cluster_count,
        })

    summary_path = OUTPUT / "event_localization_summary.csv"

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 75)
    print("EVENT LOCALIZATION SUMMARY")
    print("=" * 75)

    for row in rows:
        print(
            f"{row['query']:18s} | "
            f"localized={str(row['localized']):5s} | "
            f"matches={row['num_matches']:5d} | "
            f"inliers={row['num_inliers']:4d} | "
            f"ratio={row['inlier_ratio']:.3f}"
        )

    successes = sum(row["localized"] for row in rows)

    print("-" * 75)
    print(f"Localized: {successes}/{len(rows)}")

    if successes:
        inliers = [
            row["num_inliers"]
            for row in rows
            if row["localized"]
        ]
        print(f"Median PnP inliers: {np.median(inliers):.1f}")

    print(f"\nSummary: {summary_path}")
    print(f"Pose results: {RESULTS}")
    print(f"Logs: {logs_path}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("EVENT CAMERA LOCALIZATION IN RGB-BUILT COMMON MAP")
    print("=" * 75)

    check_inputs()

    reconstruction = load_reconstruction()

    map_feature_names = load_feature_names(MAP_FEATURES)
    query_feature_names = load_feature_names(QUERY_FEATURES)

    print(f"Map feature groups: {len(map_feature_names)}")
    print(f"Query feature groups: {len(query_feature_names)}")

    create_query_file()

    create_pairs(
        reconstruction,
        map_feature_names,
        query_feature_names,
    )

    run_matching()
    run_localization()
    summarize_results()


if __name__ == "__main__":
    main()
