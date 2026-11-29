#!/usr/bin/env python3

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import pycolmap
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "hloc"))

from hloc import extract_features, match_features
from hloc import pairs_from_retrieval, localize_sfm


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"

MAP_IMAGES = DATA / "colmap_images"
QUERY_IMAGES = DATA / "queries/images"
REFERENCE_SFM = DATA / "reconstruction/calibrated/sparse/1"

OUTPUT = DATA / "hloc"

CAMERA_LINE = (
    "OPENCV 640 480 "
    "766.536025127154 767.5749459126396 "
    "291.0503512057777 227.4060484950132 "
    "-0.36965913545735024 0.17414034009883844 "
    "0.003915245015812422 0.003666687416655559"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-queries", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--ransac-thresh", type=float, default=12.0)
    return parser.parse_args()


def main():
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("\n=== Loading COLMAP reconstruction ===")
    reconstruction = pycolmap.Reconstruction(REFERENCE_SFM)

    map_names = sorted(
        image.name for image in reconstruction.images.values()
    )

    print(f"Registered map images: {len(map_names)}")

    # Select evenly distributed query images.
    all_queries = sorted(
        p.name for p in QUERY_IMAGES.glob("*.png")
    )

    if args.num_queries >= len(all_queries):
        query_names = all_queries
    else:
        indices = np.linspace(
            0, len(all_queries) - 1,
            args.num_queries,
            dtype=int,
        )
        query_names = [all_queries[i] for i in indices]

    print(f"Available queries: {len(all_queries)}")
    print(f"Selected queries: {len(query_names)}")

    # Write query list with calibrated RGB intrinsics.
    query_list = OUTPUT / "queries_with_intrinsics.txt"

    with open(query_list, "w") as f:
        for name in query_names:
            f.write(f"{name} {CAMERA_LINE}\n")

    # Save the selected query names for reproducibility.
    with open(OUTPUT / "selected_queries.txt", "w") as f:
        f.write("\n".join(query_names) + "\n")

    # Feature configurations.
    local_conf = extract_features.confs["superpoint_aachen"]
    global_conf = extract_features.confs["netvlad"]
    matcher_conf = match_features.confs["superpoint+lightglue"]

    # Separate feature files for map and query images.
    map_local = OUTPUT / "map_superpoint.h5"
    query_local = OUTPUT / "query_superpoint.h5"

    map_global = OUTPUT / "map_netvlad.h5"
    query_global = OUTPUT / "query_netvlad.h5"

    print("\n=== Extracting map SuperPoint features ===")
    extract_features.main(
        local_conf,
        MAP_IMAGES,
        OUTPUT,
        image_list=map_names,
        feature_path=map_local,
    )

    print("\n=== Extracting query SuperPoint features ===")
    extract_features.main(
        local_conf,
        QUERY_IMAGES,
        OUTPUT,
        image_list=query_names,
        feature_path=query_local,
    )

    print("\n=== Extracting map NetVLAD descriptors ===")
    extract_features.main(
        global_conf,
        MAP_IMAGES,
        OUTPUT,
        image_list=map_names,
        feature_path=map_global,
    )

    print("\n=== Extracting query NetVLAD descriptors ===")
    extract_features.main(
        global_conf,
        QUERY_IMAGES,
        OUTPUT,
        image_list=query_names,
        feature_path=query_global,
    )

    # Retrieve candidate reference images.
    pairs = OUTPUT / f"pairs_top{args.top_k}.txt"

    print("\n=== Retrieving candidate map images ===")
    pairs_from_retrieval.main(
        query_global,
        pairs,
        args.top_k,
        db_model=REFERENCE_SFM,
        db_descriptors=map_global,
    )

    # Match local features.
    matches = OUTPUT / "matches_superpoint_lightglue.h5"

    print("\n=== Matching SuperPoint features with LightGlue ===")
    match_features.main(
        matcher_conf,
        pairs,
        query_local,
        matches=matches,
        features_ref=map_local,
    )

    # Estimate query camera poses.
    results = OUTPUT / "localization_results.txt"

    print("\n=== Running PnP localization ===")
    localize_sfm.main(
        REFERENCE_SFM,
        query_list,
        pairs,
        query_local,
        matches,
        results,
        ransac_thresh=args.ransac_thresh,
        covisibility_clustering=True,
    )

    # Inspect logs to distinguish successful PnP poses from failures.
    logs_path = Path(str(results) + "_logs.pkl")

    with open(logs_path, "rb") as f:
        logs = pickle.load(f)

    rows = []

    for name in query_names:
        entry = logs["loc"].get(name)

        success = False
        num_inliers = 0
        num_matches = 0
        best_cluster = None

        if entry is not None:
            best_cluster = entry.get("best_cluster")

            if best_cluster is not None:
                cluster_log = entry["log_clusters"][best_cluster]
                pnp = cluster_log["PnP_ret"]

                if pnp is not None:
                    success = True
                    num_inliers = int(pnp["num_inliers"])

                num_matches = int(cluster_log["num_matches"])

        rows.append({
            "image": name,
            "localized": success,
            "num_inliers": num_inliers,
            "num_matches": num_matches,
            "best_cluster": best_cluster,
        })

    csv_path = OUTPUT / "localization_summary.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    successes = sum(row["localized"] for row in rows)

    print("\n========== WP1 LOCALIZATION SUMMARY ==========")
    print(f"Queries evaluated: {len(rows)}")
    print(f"Successfully localized: {successes}")
    print(f"Failed: {len(rows) - successes}")
    print(f"Success rate: {100 * successes / len(rows):.2f}%")

    successful_inliers = [
        row["num_inliers"] for row in rows if row["localized"]
    ]

    if successful_inliers:
        print(
            "Inliers (median): "
            f"{np.median(successful_inliers):.1f}"
        )
        print(
            "Inliers (minimum): "
            f"{np.min(successful_inliers)}"
        )

    print(f"\nPose results: {results}")
    print(f"Per-query summary: {csv_path}")
    print("===============================================\n")


if __name__ == "__main__":
    main()
