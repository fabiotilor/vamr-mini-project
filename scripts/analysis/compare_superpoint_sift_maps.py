from pathlib import Path

import numpy as np
import pycolmap


ROOT = Path("data/01_peanuts_light")

SIFT_PATH = ROOT / "reconstruction/calibrated/sparse/1"
SUPERPOINT_ROOT = ROOT / "reconstruction_superpoint"


def find_model_path(root):
    """Find a COLMAP model directory without assuming its model index."""
    candidates = [
        root,
        root / "sparse" / "0",
        root / "sparse" / "1",
    ]

    for path in candidates:
        if (
            (path / "cameras.bin").exists()
            or (path / "cameras.txt").exists()
        ):
            return path

    raise FileNotFoundError(
        f"No COLMAP model found under {root}"
    )


def camera_pose(image):
    """Return camera centre C and world-to-camera rotation R_cw."""
    pose = image.cam_from_world()

    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation)

    C = -R_cw.T @ t_cw

    return C, R_cw


def umeyama(source, target):
    """
    Estimate similarity transform:
        target = scale * R @ source + translation
    """
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    X = source - source_mean
    Y = target - target_mean

    covariance = Y.T @ X / len(source)

    U, singular_values, Vt = np.linalg.svd(covariance)

    D = np.eye(3)
    D[2, 2] = np.linalg.det(U @ Vt)

    R = U @ D @ Vt

    variance = np.sum(X ** 2) / len(source)
    scale = np.sum(singular_values * np.diag(D)) / variance

    translation = target_mean - scale * (R @ source_mean)

    return scale, R, translation


def rotation_error_deg(R1, R2):
    relative = R1 @ R2.T

    cosine = (np.trace(relative) - 1.0) / 2.0
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def report(name, values, unit):
    values = np.asarray(values)

    print(f"\n{name} ({unit}):")
    print(f"  Median: {np.median(values):.6f}")
    print(f"  Mean:   {np.mean(values):.6f}")
    print(f"  P90:    {np.percentile(values, 90):.6f}")
    print(f"  P95:    {np.percentile(values, 95):.6f}")
    print(f"  Max:    {np.max(values):.6f}")


def main():
    superpoint_path = find_model_path(SUPERPOINT_ROOT)

    print("Loading reconstructions...")
    print("SIFT model:       ", SIFT_PATH)
    print("SuperPoint model: ", superpoint_path)

    sift = pycolmap.Reconstruction(str(SIFT_PATH))
    superpoint = pycolmap.Reconstruction(str(superpoint_path))

    sift_images = {
        image.name: image
        for image in sift.images.values()
    }

    superpoint_images = {
        image.name: image
        for image in superpoint.images.values()
    }

    common_names = sorted(
        set(sift_images) & set(superpoint_images)
    )

    print("\n================================================")
    print("RECONSTRUCTION OVERVIEW")
    print("================================================")

    print(f"SIFT registered images:       {len(sift_images)}")
    print(f"SuperPoint registered images: {len(superpoint_images)}")
    print(f"Common registered images:     {len(common_names)}")

    if len(common_names) < 10:
        raise RuntimeError(
            "Too few common images for a reliable comparison."
        )

    sift_centres = []
    superpoint_centres = []
    sift_rotations = []
    superpoint_rotations = []

    for name in common_names:
        C_sift, R_sift = camera_pose(sift_images[name])
        C_sp, R_sp = camera_pose(superpoint_images[name])

        sift_centres.append(C_sift)
        superpoint_centres.append(C_sp)

        sift_rotations.append(R_sift)
        superpoint_rotations.append(R_sp)

    sift_centres = np.asarray(sift_centres)
    superpoint_centres = np.asarray(superpoint_centres)

    sift_rotations = np.asarray(sift_rotations)
    superpoint_rotations = np.asarray(superpoint_rotations)

    # Align SuperPoint world coordinates to SIFT world coordinates.
    scale, R_align, translation = umeyama(
        superpoint_centres,
        sift_centres,
    )

    aligned_centres = (
        scale * (R_align @ superpoint_centres.T)
    ).T + translation

    position_errors = np.linalg.norm(
        aligned_centres - sift_centres,
        axis=1,
    )

    # Transform world-to-camera rotations into the aligned world frame.
    aligned_rotations = np.asarray([
        R_sp @ R_align.T
        for R_sp in superpoint_rotations
    ])

    orientation_errors = np.asarray([
        rotation_error_deg(R_sift, R_sp_aligned)
        for R_sift, R_sp_aligned in zip(
            sift_rotations,
            aligned_rotations,
        )
    ])

    print("\n================================================")
    print("SIMILARITY ALIGNMENT")
    print("================================================")

    print(f"Scale:       {scale:.9f}")
    print(f"Rotation determinant: {np.linalg.det(R_align):.9f}")
    print(f"Translation: {translation}")

    report(
        "Camera-centre position error",
        position_errors,
        "SIFT map units",
    )

    report(
        "Camera orientation error",
        orientation_errors,
        "degrees",
    )

    print("\n================================================")
    print("INDIVIDUAL CAMERA ERRORS")
    print("================================================")

    print(
        f"{'Image':<30}"
        f"{'Position error':>18}"
        f"{'Rotation error':>18}"
    )

    for name, pos_error, rot_error in zip(
        common_names,
        position_errors,
        orientation_errors,
    ):
        print(
            f"{name:<30}"
            f"{pos_error:>18.6f}"
            f"{rot_error:>18.6f}"
        )

    print("\n================================================")
    print("DONE")
    print("================================================")


if __name__ == "__main__":
    main()
