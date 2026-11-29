#!/usr/bin/env python3

import csv
import sys
import pickle
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
HL0C = ROOT / "hloc"

sys.path.insert(0, str(HL0C))

from hloc import pairs_from_retrieval, match_features, localize_sfm
from hloc import match_features as match_module

import evaluate_wp1_localization as ev


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

REFERENCE_SFM = DATA / "reconstruction/calibrated/sparse/1"

MAP_SUPERPOINT = DATA / "hloc/map_superpoint.h5"
MAP_NETVLAD = DATA / "hloc/map_netvlad.h5"

OUTPUT = DATA / "hloc/known_pose_test"

NUM_QUERIES = 30
TOP_K = 20
RANSAC_THRESHOLD = 12


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. "
            "Rename or move it before running this experiment again."
        )

    OUTPUT.mkdir(parents=True)

    reconstruction_dir = OUTPUT / "heldout_reconstruction"

    print("\n=== Loading original reconstruction ===")

    reconstruction = pycolmap.Reconstruction(REFERENCE_SFM)

    registered = [
        image
        for image in reconstruction.images.values()
        if image.has_pose
    ]

    map_names = sorted(image.name for image in registered)

    print("Registered images:", len(map_names))

    if len(map_names) <= NUM_QUERIES:
        raise RuntimeError("Not enough registered images.")

    # Select evenly distributed registered map images.
    indices = np.linspace(
        0,
        len(map_names) - 1,
        NUM_QUERIES,
        dtype=int,
    )

    query_names = [map_names[i] for i in indices]

    print("Held-out queries:", len(query_names))

    with open(OUTPUT / "selected_queries.txt", "w") as f:
        f.write("\n".join(query_names) + "\n")

    # --------------------------------------------------------
    # Deregister held-out frames in memory.
    # --------------------------------------------------------

    print("\n=== Removing held-out frames ===")

    name_to_image = {
        image.name: image
        for image in reconstruction.images.values()
    }

    for name in query_names:
        image = name_to_image[name]
        reconstruction.deregister_frame(image.frame_id)

    remaining = reconstruction.num_reg_images()

    print("Remaining registered images:", remaining)

    if remaining != len(map_names) - len(query_names):
        raise RuntimeError(
            f"Unexpected remaining image count: {remaining}"
        )

    # Write a separate binary reconstruction.
    reconstruction_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write(reconstruction_dir)

    print("Held-out reconstruction written:", reconstruction_dir)

    # Verify that none of the held-out images remain registered.
    check = pycolmap.Reconstruction(reconstruction_dir)

    remaining_names = {
        image.name
        for image in check.images.values()
        if image.has_pose
    }

    overlap = remaining_names.intersection(query_names)

    if overlap:
        raise RuntimeError(
            f"Held-out images still registered: {sorted(overlap)}"
        )

    print("Verified: no held-out images remain registered.")

    # --------------------------------------------------------
    # Query list with optimized COLMAP intrinsics.
    # --------------------------------------------------------

    camera = next(iter(check.cameras.values()))

    camera_line = (
        f"{camera.model_name} "
        f"{camera.width} {camera.height} "
        + " ".join(str(float(x)) for x in camera.params)
    )

    query_list = OUTPUT / "queries.txt"

    with open(query_list, "w") as f:
        for name in query_names:
            f.write(f"{name} {camera_line}\n")

    # --------------------------------------------------------
    # Retrieval against only the remaining reconstruction.
    # --------------------------------------------------------

    print("\n=== Retrieving reference images ===")

    pairs = OUTPUT / "pairs.txt"

    pairs_from_retrieval.main(
        MAP_NETVLAD,
        pairs,
        TOP_K,
        query_list=query_list,
        db_model=reconstruction_dir,
        db_descriptors=MAP_NETVLAD,
    )

    pair_lines = [
        line.strip()
        for line in pairs.read_text().splitlines()
        if line.strip()
    ]

    print("Retrieved pairs:", len(pair_lines))

    # Verify no held-out image is used as a reference.
    for line in pair_lines:
        query, reference = line.split()

        if reference in query_names:
            raise RuntimeError(
                f"Held-out image used as reference: {reference}"
            )

    print("Verified: no held-out images used as references.")

    # --------------------------------------------------------
    # Match using existing SuperPoint features.
    # --------------------------------------------------------

    print("\n=== Matching with LightGlue ===")

    matches = OUTPUT / "matches.h5"

    matcher_conf = match_module.confs["superpoint+lightglue"]

    match_features.main(
        matcher_conf,
        pairs,
        MAP_SUPERPOINT,
        matches=matches,
        features_ref=MAP_SUPERPOINT,
    )

    # --------------------------------------------------------
    # PnP localization.
    # --------------------------------------------------------

    print("\n=== Running HLoc localization ===")

    results = OUTPUT / "localization_results.txt"

    localize_sfm.main(
        reconstruction_dir,
        query_list,
        pairs,
        MAP_SUPERPOINT,
        matches,
        results,
        ransac_thresh=RANSAC_THRESHOLD,
        covisibility_clustering=True,
    )

    # --------------------------------------------------------
    # Compare with original COLMAP poses.
    # --------------------------------------------------------

    print("\n=== Evaluating against original COLMAP poses ===")

    original_names, original_centers, original_rotations = (
        ev.load_colmap_poses(ev.COLMAP_IMAGES)
    )

    original = {
        name: (center, rotation)
        for name, center, rotation in zip(
            original_names,
            original_centers,
            original_rotations,
        )
    }

    estimated_names, estimated_centers, estimated_rotations = (
        ev.load_query_poses(results)
    )

    estimated = {
        name: (center, rotation)
        for name, center, rotation in zip(
            estimated_names,
            estimated_centers,
            estimated_rotations,
        )
    }

    rows = []

    for name in query_names:

        success = name in estimated

        if not success:
            rows.append({
                "image": name,
                "localized": False,
                "position_error_m": "",
                "rotation_error_deg": "",
            })
            continue

        gt_center, gt_rotation = original[name]
        est_center, est_rotation = estimated[name]

        position_error = np.linalg.norm(
            est_center - gt_center
        )

        relative_rotation = gt_rotation.T @ est_rotation

        rotation_error = np.degrees(
            Rotation.from_matrix(relative_rotation).magnitude()
        )

        rows.append({
            "image": name,
            "localized": True,
            "position_error_m": position_error,
            "rotation_error_deg": rotation_error,
        })

    csv_path = OUTPUT / "pose_errors.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "localized",
                "position_error_m",
                "rotation_error_deg",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    successful = [
        row for row in rows
        if row["localized"]
    ]

    print("\n" + "=" * 65)
    print("KNOWN-POSE LOCALIZATION RESULTS")
    print("=" * 65)

    print(f"Queries: {len(query_names)}")
    print(f"Localized: {len(successful)}/{len(query_names)}")

    if successful:

        position_errors = np.array([
            row["position_error_m"]
            for row in successful
        ])

        rotation_errors = np.array([
            row["rotation_error_deg"]
            for row in successful
        ])

        print("\nPosition error:")
        print(f"  Median: {np.median(position_errors):.4f} m")
        print(f"  Mean:   {np.mean(position_errors):.4f} m")
        print(f"  P90:    {np.percentile(position_errors, 90):.4f} m")

        print("\nRotation error:")
        print(f"  Median: {np.median(rotation_errors):.3f} deg")
        print(f"  Mean:   {np.mean(rotation_errors):.3f} deg")
        print(f"  P90:    {np.percentile(rotation_errors, 90):.3f} deg")

    print("\nPer-query results:")
    print(
        f"{'Image':<30} "
        f"{'Position (m)':>13} "
        f"{'Rotation (deg)':>15}"
    )

    for row in rows:

        if row["localized"]:
            print(
                f"{row['image']:<30} "
                f"{row['position_error_m']:>13.4f} "
                f"{row['rotation_error_deg']:>15.3f}"
            )
        else:
            print(f"{row['image']:<30} {'FAILED':>13}")

    print("\nOutput directory:", OUTPUT)
    print("Pose errors:", csv_path)


if __name__ == "__main__":
    main()
