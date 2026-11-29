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

R = Slerp(gt_ts, gt_rotations)(timestamps).as_matrix()

e = df[
    [
        "error_x_world_mm",
        "error_y_world_mm",
        "error_z_world_mm",
    ]
].to_numpy()


def rmse(vectors):
    return np.sqrt(np.mean(np.sum(vectors**2, axis=1)))


for experiment in ["before_gap", "after_gap", "control"]:
    selected = np.flatnonzero(
        df["experiment"].to_numpy() == experiment
    )

    errors = []
    camera_predictions = []
    world_predictions = []

    for test_idx in selected:
        train_idx = selected[selected != test_idx]

        # Fit camera-frame offset without the test query.
        train_camera = np.einsum(
            "nij,nj->ni",
            R[train_idx].transpose(0, 2, 1),
            e[train_idx],
        )
        camera_offset = train_camera.mean(axis=0)

        # Fit world-frame offset without the test query.
        world_offset = e[train_idx].mean(axis=0)

        # Predict the excluded query.
        camera_prediction = R[test_idx] @ camera_offset

        errors.append(e[test_idx])
        camera_predictions.append(camera_prediction)
        world_predictions.append(world_offset)

    errors = np.asarray(errors)
    camera_predictions = np.asarray(camera_predictions)
    world_predictions = np.asarray(world_predictions)

    print("\n" + "=" * 75)
    print(f"LOOCV: {experiment}")
    print("=" * 75)

    print(f"No correction:       {rmse(errors):8.3f} mm")
    print(
        f"Camera-frame offset: "
        f"{rmse(errors - camera_predictions):8.3f} mm"
    )
    print(
        f"World-frame offset:  "
        f"{rmse(errors - world_predictions):8.3f} mm"
    )

    print("\nPer-query camera-offset prediction residuals:")

    for idx, residual in zip(
        selected,
        errors - camera_predictions,
    ):
        print(
            f"{df.iloc[idx]['image']}  "
            f"{np.linalg.norm(residual):7.3f} mm"
        )
