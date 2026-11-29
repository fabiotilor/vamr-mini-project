import numpy as np
from scipy.spatial.transform import Rotation

import evaluate_wp1_localization as ev


# Load RGB timestamps and ground truth.
rgb_ts = np.loadtxt(
    ev.RGB_TIMESTAMPS, dtype=np.int64
) / 1e6

gt = np.loadtxt(ev.GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

# Load COLMAP map poses.
names, centers, rotations_wc = ev.load_colmap_poses(
    ev.COLMAP_IMAGES
)

indices = np.array([ev.frame_index(n) for n in names])

map_gt_positions, map_gt_rotations = (
    ev.interpolate_ground_truth(
        indices,
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )
)

# Position-based alignment, exactly as in the evaluator.
scale, R_align, translation = ev.umeyama_alignment(
    centers,
    map_gt_positions,
)

print(f"Map images: {len(names)}")
print(f"Sim(3) scale: {scale:.6f}")

# Test both camera hypotheses.
hypotheses = {
    "RGB cam0": rotations_wc,
    "Event cam1": np.einsum(
        "nij,jk->nik", rotations_wc, ev.R_01
    ),
}

# Ground-truth quaternion interpreted both ways.
gt_direct = map_gt_rotations
gt_inverse = gt_direct.transpose(0, 2, 1)

for camera_name, map_rotations in hypotheses.items():

    predicted = np.einsum(
        "ij,njk->nik", R_align, map_rotations
    )

    print("\n" + "=" * 65)
    print(camera_name)
    print("=" * 65)

    for convention_name, gt_R in [
        ("GT quaternion used directly", gt_direct),
        ("GT quaternion transposed", gt_inverse),
    ]:
        relative = np.einsum(
            "nij,njk->nik",
            gt_R.transpose(0, 2, 1),
            predicted,
        )

        errors = np.degrees(
            Rotation.from_matrix(relative).magnitude()
        )

        print(f"\n{convention_name}")
        print(f"  Median: {np.median(errors):.3f} deg")
        print(f"  Mean:   {np.mean(errors):.3f} deg")
        print(f"  P90:    {np.percentile(errors, 90):.3f} deg")
        print(f"  P95:    {np.percentile(errors, 95):.3f} deg")
