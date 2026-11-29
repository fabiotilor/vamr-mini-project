#!/usr/bin/env python3

from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from PIL import Image

ROOT = Path.cwd()
DATA = ROOT / "data" / "01_peanuts_light"
OUT = DATA / "event_feature_test"
IMAGES = OUT / "images"
OUT.mkdir(parents=True, exist_ok=True)
IMAGES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "hloc"))

from hloc import extract_features, match_features
from hloc.utils.parsers import names_to_pair


FRAME_IDS = [500, 1770]
HALF_WINDOW_US = 5000
TAU_US = 5000.0
WIDTH, HEIGHT = 640, 480

FEATURES = OUT / "features.h5"
PAIRS = OUT / "pairs.txt"
MATCHES = OUT / "matches.h5"


def lower_bound(dataset, value):
    lo, hi = 0, len(dataset)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(dataset[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def make_event_images(frame_id, timestamp, t_ds, x_ds, y_ds):
    start_t = timestamp - HALF_WINDOW_US
    end_t = timestamp + HALF_WINDOW_US

    start_idx = lower_bound(t_ds, start_t)
    end_idx = lower_bound(t_ds, end_t)

    t = np.asarray(t_ds[start_idx:end_idx], dtype=np.int64)
    x = np.asarray(x_ds[start_idx:end_idx], dtype=np.int64)
    y = np.asarray(y_ds[start_idx:end_idx], dtype=np.int64)

    counts = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)
    np.add.at(counts, (y, x), 1)

    nonzero = counts[counts > 0]
    if len(nonzero):
        scale = max(float(np.percentile(nonzero, 99.5)), 1.0)
        count_img = np.sqrt(counts.astype(np.float32) / scale)
        count_img = (np.clip(count_img, 0, 1) * 255).astype(np.uint8)
    else:
        count_img = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    last_event = np.full((HEIGHT, WIDTH), -1, dtype=np.int64)
    if len(t):
        np.maximum.at(last_event, (y, x), t)

    time_img = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    active = last_event >= 0
    if np.any(active):
        age = end_t - last_event[active]
        intensity = np.exp(-age.astype(np.float32) / TAU_US)
        time_img[active] = (np.clip(intensity, 0, 1) * 255).astype(np.uint8)

    rgb_path = DATA / "images" / f"frame_{frame_id:010d}.png"
    rgb = Image.open(rgb_path).convert("RGB")

    if rgb.size != (WIDTH, HEIGHT):
        raise ValueError(f"Unexpected RGB dimensions: {rgb.size}")

    names = {
        "rgb": f"rgb_{frame_id:04d}.png",
        "count": f"count_{frame_id:04d}.png",
        "time": f"time_{frame_id:04d}.png",
    }

    rgb.save(IMAGES / names["rgb"])
    Image.fromarray(count_img).save(IMAGES / names["count"])
    Image.fromarray(time_img).save(IMAGES / names["time"])

    print(
        f"Frame {frame_id}: {len(t):,} events, "
        f"{np.count_nonzero(counts):,} occupied pixels"
    )

    return names


def print_feature_statistics(feature_path, names):
    print("\n" + "=" * 76)
    print("SUPERPOINT KEYPOINT STATISTICS")
    print("=" * 76)

    with h5py.File(feature_path, "r") as f:
        for label, name in names.items():
            kp = f[name]["keypoints"][:]
            x, y = kp[:, 0], kp[:, 1]

            # Count occupied cells in a 4x4 image grid.
            grid_x = np.clip((x / WIDTH * 4).astype(int), 0, 3)
            grid_y = np.clip((y / HEIGHT * 4).astype(int), 0, 3)
            occupied_cells = len(set(zip(grid_x, grid_y)))

            print(
                f"{label:12s} {name:20s} "
                f"keypoints={len(kp):4d} | "
                f"occupied grid cells={occupied_cells:2d}/16"
            )


def analyze_matches(feature_path, match_path, pairs):
    print("\n" + "=" * 76)
    print("LIGHTGLUE MATCHING AND FUNDAMENTAL-MATRIX CHECK")
    print("=" * 76)

    with h5py.File(feature_path, "r") as f, \
         h5py.File(match_path, "r") as m:

        for name0, name1 in pairs:
            pair_key = names_to_pair(name0, name1)

            if pair_key not in m:
                print(f"\n{name0} -> {name1}: no match group found")
                continue

            matches0 = m[pair_key]["matches0"][:]
            valid = matches0 >= 0
            idx0 = np.where(valid)[0]
            idx1 = matches0[valid]

            kp0 = f[name0]["keypoints"][:]
            kp1 = f[name1]["keypoints"][:]

            pts0 = kp0[idx0]
            pts1 = kp1[idx1]

            n_matches = len(idx0)

            print(f"\n{name0} -> {name1}")
            print(f"  LightGlue matches: {n_matches}")

            if n_matches < 8:
                print("  Fundamental matrix: insufficient matches")
                continue

            F, inliers = cv2.findFundamentalMat(
                pts0.astype(np.float32),
                pts1.astype(np.float32),
                cv2.FM_RANSAC,
                2.0,
                0.999,
            )

            if F is None or inliers is None:
                print("  Fundamental matrix: estimation failed")
                continue

            n_inliers = int(inliers.sum())
            ratio = n_inliers / n_matches

            print(f"  F-RANSAC inliers: {n_inliers}")
            print(f"  F-RANSAC inlier ratio: {ratio:.3f}")

            # This is an approximate diagnostic, not calibrated pose
            # verification. The two cameras have different intrinsics
            # and lens distortion.


def main():
    print("Preparing RGB and event images...")

    timestamps = np.loadtxt(
        DATA / "images_timestamps.txt",
        dtype=np.int64,
    )

    names = {}

    with h5py.File(DATA / "events.h5", "r") as f:
        t_ds = f["t"]
        x_ds = f["x"]
        y_ds = f["y"]

        for frame_id in FRAME_IDS:
            timestamp = int(timestamps[frame_id])
            names[frame_id] = make_event_images(
                frame_id, timestamp, t_ds, x_ds, y_ds
            )

    # Six images total: RGB, event count and time surface at each frame.
    image_names = []
    for frame_id in FRAME_IDS:
        image_names.extend(names[frame_id].values())

    print("\nImages prepared:")
    for name in image_names:
        print(" ", name)

    print("\nExtracting SuperPoint features...")
    feature_conf = extract_features.confs["superpoint_aachen"]

    extract_features.main(
        feature_conf,
        IMAGES,
        OUT,
        image_list=image_names,
        feature_path=FEATURES,
        overwrite=True,
    )

    print_feature_statistics(FEATURES, {
        f"{frame_id}_{kind}": name
        for frame_id, frame_names in names.items()
        for kind, name in frame_names.items()
    })

    # Match each event representation against the RGB image
    # captured at the corresponding timestamp.
    pairs = []
    for frame_id in FRAME_IDS:
        rgb_name = names[frame_id]["rgb"]
        pairs.append((rgb_name, names[frame_id]["count"]))
        pairs.append((rgb_name, names[frame_id]["time"]))

    with open(PAIRS, "w") as f:
        for name0, name1 in pairs:
            f.write(f"{name0} {name1}\n")

    print("\nRunning LightGlue...")
    matcher_conf = match_features.confs["superpoint+lightglue"]

    match_features.main(
        matcher_conf,
        PAIRS,
        FEATURES,
        matches=MATCHES,
        overwrite=True,
    )

    analyze_matches(FEATURES, MATCHES, pairs)

    print("\n" + "=" * 76)
    print("EXPERIMENT COMPLETE")
    print("=" * 76)
    print(f"Images:   {IMAGES}")
    print(f"Features: {FEATURES}")
    print(f"Pairs:    {PAIRS}")
    print(f"Matches:  {MATCHES}")


if __name__ == "__main__":
    main()
