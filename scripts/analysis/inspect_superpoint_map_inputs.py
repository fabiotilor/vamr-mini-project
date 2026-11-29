import sys
from pathlib import Path

import h5py
import pycolmap

ROOT = Path("data/01_peanuts_light")
FEATURES = ROOT / "hloc/map_superpoint.h5"

with h5py.File(FEATURES, "r") as f:
    feature_names = set(f.keys())

print(f"SuperPoint feature images: {len(feature_names)}")

for model_dir in [
    ROOT / "reconstruction/calibrated/sparse/0",
    ROOT / "reconstruction/calibrated/sparse/1",
]:
    print("\n" + "=" * 70)
    print(f"MODEL: {model_dir}")

    try:
        rec = pycolmap.Reconstruction(str(model_dir))
    except Exception as e:
        print(f"Could not load: {e}")
        continue

    images = rec.images
    registered_names = {img.name for img in images.values()}

    print(f"Registered images: {len(registered_names)}")
    print(f"3D points: {rec.num_points3D()}")
    print(f"Cameras: {len(rec.cameras)}")
    print(f"Feature images in model: {len(feature_names & registered_names)}")
    print(f"Feature images missing from model: {len(feature_names - registered_names)}")

    if feature_names - registered_names:
        print("First missing:", sorted(feature_names - registered_names)[:5])

    for camera_id, camera in rec.cameras.items():
        print(f"\nCamera ID: {camera_id}")
        print(f"Model: {camera.model_name}")
        print(f"Resolution: {camera.width} x {camera.height}")
        print(f"Parameters: {camera.params}")

    if len(feature_names & registered_names) == len(feature_names):
        print("\nAll SuperPoint feature images are registered in this model.")
