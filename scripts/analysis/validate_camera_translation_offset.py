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


def fit_camera_offset(indices):
    """Fit e_world = R_gt @ d_camera using training observations."""
    camera_errors = np.einsum(
        "nij,nj->ni",
        R_gt[indices].transpose(0, 2, 1),
        e_world[indices],
    )
    return camera_errors.mean(axis=0)


def fit_world_offset(indices):
    return e_world[indices].mean(axis=0)


def evaluate(indices, camera_offset, world_offset):
    R = R_gt[indices]
    errors = e_world[indices]

    predicted_camera = np.einsum(
        "nij,j->ni",
        R,
        camera_offset,
    )

    predicted_world = np.repeat(
        world_offset[None, :],
        len(indices),
        axis=0,
    )

    residual_camera = errors - predicted_camera
    residual_world = errors - predicted_world

    def stats(residual):
        norms = np.linalg.norm(residual, axis=1)
        return (
            np.sqrt(np.mean(norms ** 2)),
            np.median(norms),
            np.mean(norms),
        )

    return stats(errors), stats(residual_world), stats(residual_camera)


def print_result(label, train_indices, test_indices):
    camera_offset = fit_camera_offset(train_indices)
    world_offset = fit_world_offset(train_indices)

    raw, world, camera = evaluate(
        test_indices,
        camera_offset,
        world_offset,
    )

    print("\n" + "=" * 85)
    print(label)
    print("=" * 85)

    print(
        "Training camera offset (mm): "
        + np.array2string(camera_offset, precision=3)
    )
    print(
        "Training world offset (mm):  "
        + np.array2string(world_offset, precision=3)
    )

    print(
        f"{'Model':28s} {'RMSE':>12s} "
        f"{'Median':>12s} {'Mean':>12s}"
    )

    for name, result in [
        ("No correction", raw),
        ("World offset", world),
        ("Camera offset", camera),
    ]:
        print(
            f"{name:28s} "
            f"{result[0]:10.3f} mm "
            f"{result[1]:10.3f} mm "
            f"{result[2]:10.3f} mm"
        )


groups = {
    name: np.flatnonzero(
        df["experiment"].to_numpy() == name
    )
    for name in ["before_gap", "after_gap", "control"]
}

# ---------------------------------------------------------
# A. Fit on control only, predict the other two experiments.
# ---------------------------------------------------------

control = groups["control"]
before = groups["before_gap"]
after = groups["after_gap"]

print_result(
    "FIT ON CONTROL, TEST ON BEFORE GAP",
    control,
    before,
)

print_result(
    "FIT ON CONTROL, TEST ON AFTER GAP",
    control,
    after,
)

# ---------------------------------------------------------
# B. Leave-one-experiment-out validation.
# ---------------------------------------------------------

for held_out in ["before_gap", "after_gap", "control"]:
    training = np.concatenate([
        indices
        for name, indices in groups.items()
        if name != held_out
    ])

    print_result(
        f"LEAVE-ONE-EXPERIMENT-OUT: TEST ON {held_out.upper()}",
        training,
        groups[held_out],
    )

# ---------------------------------------------------------
# C. Fit and evaluate separately within each experiment.
#    This is an in-sample reference, not validation.
# ---------------------------------------------------------

for name, indices in groups.items():
    camera_offset = fit_camera_offset(indices)
    world_offset = fit_world_offset(indices)

    raw, world, camera = evaluate(
        indices,
        camera_offset,
        world_offset,
    )

    print("\n" + "=" * 85)
    print(f"IN-SAMPLE REFERENCE: {name.upper()}")
    print("=" * 85)

    print(
        "Camera offset (mm): "
        + np.array2string(camera_offset, precision=3)
    )

    print(f"Raw RMSE:             {raw[0]:.3f} mm")
    print(f"World-offset RMSE:    {world[0]:.3f} mm")
    print(f"Camera-offset RMSE:   {camera[0]:.3f} mm")
