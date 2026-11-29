#!/usr/bin/env python3

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

DATA = "data/01_peanuts_light"

df = pd.read_csv(
    f"{DATA}/hloc/leaveout_position_vectors.csv"
)

rgb_ts = np.loadtxt(
    f"{DATA}/images_timestamps.txt",
    dtype=np.int64,
) / 1e6

gt = np.loadtxt(
    f"{DATA}/stamped_groundtruth.txt",
    comments="#",
)

gt_ts = gt[:, 0]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

# Recover each query's original GT orientation.
indices = df["frame_index"].to_numpy(dtype=int)
timestamps = rgb_ts[indices]

R_gt = Slerp(gt_ts, gt_rotations)(timestamps).as_matrix()

e_world = df[
    [
        "error_x_world_mm",
        "error_y_world_mm",
        "error_z_world_mm",
    ]
].to_numpy()

e_camera = df[
    [
        "error_x_camera_mm",
        "error_y_camera_mm",
        "error_z_camera_mm",
    ]
].to_numpy()


def evaluate(label, world_errors, rotations):
    """
    Compare:
      1. Zero-offset model
      2. One constant world-frame translation
      3. One constant camera-frame translation
    """

    # Model 1: no systematic translation.
    predicted_zero = np.zeros_like(world_errors)

    # Model 2: one constant world-frame vector.
    world_offset = world_errors.mean(axis=0)
    predicted_world = np.repeat(
        world_offset[None, :],
        len(world_errors),
        axis=0,
    )

    # Model 3: one constant camera-frame vector.
    # e_world = R_gt @ d_camera
    camera_vectors = np.einsum(
        "nij,nj->ni",
        rotations.transpose(0, 2, 1),
        world_errors,
    )

    camera_offset = camera_vectors.mean(axis=0)

    predicted_camera = np.einsum(
        "nij,j->ni",
        rotations,
        camera_offset,
    )

    models = [
        ("Zero offset", predicted_zero),
        ("Constant world offset", predicted_world),
        ("Constant camera offset", predicted_camera),
    ]

    print("\n" + "=" * 80)
    print(label)
    print("=" * 80)

    print(
        "\nFitted constant world offset (mm): "
        + np.array2string(world_offset, precision=3)
    )
    print(
        "Fitted constant camera offset (mm): "
        + np.array2string(camera_offset, precision=3)
    )

    for name, prediction in models:
        residuals = world_errors - prediction
        norms = np.linalg.norm(residuals, axis=1)

        print(
            f"{name:27s} "
            f"RMSE={np.sqrt(np.mean(norms**2)):7.3f} mm  "
            f"median={np.median(norms):7.3f} mm  "
            f"mean={np.mean(norms):7.3f} mm"
        )

    # Show the camera-frame displacement variation.
    print(
        "\nCamera-frame component standard deviation (mm): "
        + np.array2string(
            camera_vectors.std(axis=0),
            precision=3,
        )
    )


evaluate("ALL QUERIES", e_world, R_gt)

for experiment, group in df.groupby("experiment", sort=False):
    positions = group.index.to_numpy()
    evaluate(
        experiment,
        e_world[positions],
        R_gt[positions],
    )

print("\nPer-query camera-frame error vectors:")
for i, row in df.iterrows():
    print(
        f"{row['experiment']:12s} "
        f"{row['image']}  "
        f"({e_camera[i,0]:+7.2f},"
        f"{e_camera[i,1]:+7.2f},"
        f"{e_camera[i,2]:+7.2f}) mm"
    )
