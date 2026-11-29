import sys
from pathlib import Path

import h5py

sys.path.insert(0, str(Path.cwd() / "hloc"))

from hloc import match_features


ROOT = Path("data/01_peanuts_light")
HLOC = ROOT / "hloc"

FEATURES = HLOC / "map_superpoint.h5"
PAIRS = HLOC / "map_pairs_netvlad.txt"
MATCHES = HLOC / "map_matches_superpoint_lightglue.h5"

assert FEATURES.exists(), FEATURES
assert PAIRS.exists(), PAIRS

# Verify that the feature file contains the expected reference images.
with h5py.File(FEATURES, "r") as f:
    image_names = sorted(f.keys())

print(f"Reference images: {len(image_names)}")
print(f"Feature file: {FEATURES}")
print(f"Pairs file: {PAIRS}")

if len(image_names) != 315:
    raise RuntimeError(
        f"Expected 315 reference images, found {len(image_names)}"
    )

with PAIRS.open() as f:
    pairs = [line.strip() for line in f if line.strip()]

print(f"Retrieval pairs: {len(pairs)}")

if len(pairs) != 6300:
    raise RuntimeError(
        f"Expected 6300 retrieval pairs, found {len(pairs)}"
    )

print("\nRunning SuperPoint + LightGlue matching...")

match_features.main(
    conf=match_features.confs["superpoint+lightglue"],
    pairs=PAIRS,
    features=FEATURES,
    matches=MATCHES,
    overwrite=True,
)

print("\nMatching completed.")
print(f"Output: {MATCHES}")
print(f"Output size: {MATCHES.stat().st_size / 1024**2:.1f} MB")
