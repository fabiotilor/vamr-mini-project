import sys
from pathlib import Path

import h5py
import numpy as np
import pycolmap

sys.path.insert(0, str(Path.cwd() / "hloc"))

from hloc import reconstruction


ROOT = Path("data/01_peanuts_light")

IMAGE_DIR = ROOT / "colmap_images"
FEATURES = ROOT / "hloc/map_superpoint.h5"
PAIRS = ROOT / "hloc/map_pairs_netvlad.txt"
MATCHES = ROOT / "hloc/map_matches_superpoint_lightglue.h5"

CALIBRATION_MODEL = ROOT / "reconstruction/calibrated/sparse/1"
OUTPUT = ROOT / "reconstruction_superpoint"


# ------------------------------------------------------------
# 1. Validate inputs
# ------------------------------------------------------------

for path in [IMAGE_DIR, FEATURES, PAIRS, MATCHES, CALIBRATION_MODEL]:
    if not path.exists():
        raise FileNotFoundError(path)

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise RuntimeError(
        f"Output directory already exists and is not empty: {OUTPUT}\n"
        "Move or rename it before running this script."
    )

OUTPUT.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Load the original calibrated camera
# ------------------------------------------------------------

print("=" * 70)
print("LOADING ORIGINAL CALIBRATION")
print("=" * 70)

calibration = pycolmap.Reconstruction(str(CALIBRATION_MODEL))

if len(calibration.cameras) != 1:
    raise RuntimeError(
        f"Expected one camera, found {len(calibration.cameras)}"
    )

original_camera = next(iter(calibration.cameras.values()))

if original_camera.model_name != "OPENCV":
    raise RuntimeError(
        f"Expected OPENCV, got {original_camera.model_name}"
    )

if (original_camera.width, original_camera.height) != (640, 480):
    raise RuntimeError("Unexpected camera resolution.")

camera_params = ",".join(
    f"{x:.12g}" for x in original_camera.params
)

print(f"Camera model: {original_camera.model_name}")
print(f"Resolution: {original_camera.width} x {original_camera.height}")
print(f"Parameters: {original_camera.params}")


# ------------------------------------------------------------
# 3. Read the exact reference image list
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("VALIDATING REFERENCE IMAGES")
print("=" * 70)

with h5py.File(FEATURES, "r") as f:
    image_names = sorted(f.keys())

if len(image_names) != 315:
    raise RuntimeError(
        f"Expected 315 feature images, got {len(image_names)}"
    )

missing = [
    name for name in image_names
    if not (IMAGE_DIR / name).is_file()
]

if missing:
    raise RuntimeError(f"Missing reference images: {missing[:10]}")

print(f"Reference images: {len(image_names)}")
print(f"Image directory: {IMAGE_DIR}")
print("All feature images exist.")


# ------------------------------------------------------------
# 4. Configure reconstruction
# ------------------------------------------------------------

image_options = {
    "camera_model": "OPENCV",
    "camera_params": camera_params,
}

mapper_options = {
    "num_threads": 8,
    "min_num_matches": 15,

    # Keep the original calibration fixed during bundle adjustment.
    "ba_refine_focal_length": False,
    "ba_refine_principal_point": False,
    "ba_refine_extra_params": False,

    # Do not create multiple competing models.
    "multiple_models": False,
    "max_num_models": 1,
}


# ------------------------------------------------------------
# 5. Run HLoc reconstruction
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("BUILDING SUPERPOINT RECONSTRUCTION")
print("=" * 70)

print(f"Output: {OUTPUT}")
print(f"Features: {FEATURES}")
print(f"Pairs: {PAIRS}")
print(f"Matches: {MATCHES}")
print("Camera mode: SINGLE")
print("Camera calibration: fixed")

result = reconstruction.main(
    sfm_dir=OUTPUT,
    image_dir=IMAGE_DIR,
    pairs=PAIRS,
    features=FEATURES,
    matches=MATCHES,
    camera_mode=pycolmap.CameraMode.SINGLE,
    verbose=True,
    image_list=image_names,
    image_options=image_options,
    mapper_options=mapper_options,
)

if result is None:
    raise RuntimeError("COLMAP failed to produce a reconstruction.")


# ------------------------------------------------------------
# 6. Report results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SUPERPOINT RECONSTRUCTION RESULTS")
print("=" * 70)

print(f"Registered images: {result.num_reg_images()}")
print(f"3D points: {result.num_points3D()}")
print(f"Cameras: {len(result.cameras)}")

for camera_id, camera in result.cameras.items():
    print(f"\nCamera ID: {camera_id}")
    print(f"Model: {camera.model_name}")
    print(f"Resolution: {camera.width} x {camera.height}")
    print(f"Parameters: {camera.params}")

    difference = np.asarray(camera.params) - np.asarray(
        original_camera.params
    )
    print(f"Calibration difference: {difference}")

print(f"\nReconstruction saved to: {OUTPUT}")

print("\nDone.")
