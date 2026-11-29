#!/usr/bin/env python3

from pathlib import Path
import sys

import h5py
import numpy as np
import pycolmap

sys.path.insert(0, str(Path.cwd() / "hloc"))
from hloc import reconstruction


ROOT = Path("data/01_peanuts_light")
HL0C = ROOT / "hloc"

IMAGE_DIR = ROOT / "colmap_images"
FEATURES = HL0C / "map_superpoint.h5"
MATCHES = HL0C / "map_matches_superpoint_lightglue.h5"
ALL_PAIRS = HL0C / "map_pairs_netvlad.txt"

CALIBRATION_MODEL = ROOT / "reconstruction/calibrated/sparse/1"

OUTPUT_ROOT = ROOT / "leaveout_experiments"

WINDOWS = {
    "before_gap": (1440, 1470),
    "after_gap": (1615, 1650),
    "control": (500, 530),
}


def frame_index(name):
    return int(name.split("_")[-1].split(".")[0])


def read_pairs(path):
    pairs = []
    with path.open() as f:
        for line in f:
            fields = line.split()
            if len(fields) >= 2:
                pairs.append((fields[0], fields[1]))
    return pairs


def write_pairs(path, pairs):
    with path.open("w") as f:
        for a, b in pairs:
            f.write(f"{a} {b}\n")


def main():
    for path in [
        IMAGE_DIR,
        FEATURES,
        MATCHES,
        ALL_PAIRS,
        CALIBRATION_MODEL,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    with h5py.File(FEATURES, "r") as f:
        all_images = sorted(f.keys())

    image_set = set(all_images)
    pairs = read_pairs(ALL_PAIRS)

    calibration = pycolmap.Reconstruction(str(CALIBRATION_MODEL))
    if len(calibration.cameras) != 1:
        raise RuntimeError("Expected exactly one calibration camera.")

    camera = next(iter(calibration.cameras.values()))
    if camera.model_name != "OPENCV":
        raise RuntimeError("Expected OPENCV calibration.")

    camera_params = ",".join(f"{x:.12g}" for x in camera.params)

    image_options = {
        "camera_model": "OPENCV",
        "camera_params": camera_params,
    }

    mapper_options = {
        "num_threads": 8,
        "min_num_matches": 15,
        "ba_refine_focal_length": False,
        "ba_refine_principal_point": False,
        "ba_refine_extra_params": False,
        "multiple_models": False,
        "max_num_models": 1,
    }

    with h5py.File(MATCHES, "r") as match_file:
        for label, (start, end) in WINDOWS.items():
            print("\n" + "=" * 75)
            print(f"EXPERIMENT: {label}")
            print("=" * 75)

            held = sorted(
                [
                    name for name in all_images
                    if start <= frame_index(name) <= end
                ],
                key=frame_index,
            )

            retained = sorted(image_set - set(held))

            if not held:
                raise RuntimeError(f"No held-out images for {label}")

            # Keep only pairs whose two endpoints are retained.
            map_pairs = [
                (a, b)
                for a, b in pairs
                if a in set(retained) and b in set(retained)
            ]

            # For held-out localization, use only held-out -> retained pairs.
            query_pairs = []
            for query in held:
                for a, b in pairs:
                    if a == query and b in set(retained):
                        query_pairs.append((a, b))
                    elif b == query and a in set(retained):
                        query_pairs.append((query, a))

            # Verify that every query pair has stored matches.
            for query, reference in query_pairs:
                direct = (
                    query in match_file
                    and reference in match_file[query]
                )
                reverse = (
                    reference in match_file
                    and query in match_file[reference]
                )
                if not (direct or reverse):
                    raise RuntimeError(
                        f"Missing match pair: {query}, {reference}"
                    )

            retrieval_counts = {
                query: sum(q == query for q, _ in query_pairs)
                for query in held
            }

            print(f"Held-out images: {len(held)}")
            print(f"Retained images: {len(retained)}")
            print(f"Map retrieval pairs: {len(map_pairs)}")
            print(f"Query retrieval pairs: {len(query_pairs)}")

            for query in held:
                print(
                    f"  {frame_index(query):4d}: "
                    f"{retrieval_counts[query]} retained references"
                )

                if retrieval_counts[query] < 5:
                    raise RuntimeError(
                        f"Insufficient retrieval coverage for {query}"
                    )

            experiment_dir = OUTPUT_ROOT / label
            experiment_dir.mkdir(parents=True, exist_ok=True)

            map_dir = experiment_dir / "reconstruction"
            if map_dir.exists() and any(map_dir.iterdir()):
                raise RuntimeError(
                    f"Output already exists: {map_dir}\n"
                    "Move it before rebuilding."
                )

            map_dir.mkdir(parents=True, exist_ok=True)

            retained_list = experiment_dir / "retained_images.txt"
            held_list = experiment_dir / "heldout_images.txt"
            map_pairs_path = experiment_dir / "map_pairs.txt"
            query_pairs_path = experiment_dir / "query_pairs.txt"

            retained_list.write_text(
                "".join(f"{name}\n" for name in retained)
            )
            held_list.write_text(
                "".join(f"{name}\n" for name in held)
            )
            write_pairs(map_pairs_path, map_pairs)
            write_pairs(query_pairs_path, query_pairs)

            print("\nBuilding reconstruction...")
            result = reconstruction.main(
                sfm_dir=map_dir,
                image_dir=IMAGE_DIR,
                pairs=map_pairs_path,
                features=FEATURES,
                matches=MATCHES,
                camera_mode=pycolmap.CameraMode.SINGLE,
                verbose=True,
                image_list=retained,
                image_options=image_options,
                mapper_options=mapper_options,
            )

            if result is None:
                raise RuntimeError(
                    f"COLMAP failed to build map for {label}"
                )

            print("\nMAP RESULTS")
            print(f"Registered images: {result.num_reg_images()}")
            print(f"Retained input images: {len(retained)}")
            print(f"3D points: {result.num_points3D()}")
            print(f"Output: {map_dir}")

            registered_names = {
                image.name for image in result.images.values()
            }

            print(
                "Registered fraction: "
                f"{len(registered_names)}/{len(retained)}"
            )

            if registered_names & set(held):
                raise RuntimeError(
                    "A held-out image unexpectedly entered the map."
                )

    print("\nAll leave-out maps completed.")


if __name__ == "__main__":
    main()
