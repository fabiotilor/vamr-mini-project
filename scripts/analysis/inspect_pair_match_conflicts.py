import sqlite3
import numpy as np
from collections import Counter

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
IMAGE_ID1 = 344
IMAGE_ID2 = 348
MAX_IMAGE_ID = 2147483647

pair_id = min(IMAGE_ID1, IMAGE_ID2) * MAX_IMAGE_ID + max(IMAGE_ID1, IMAGE_ID2)

conn = sqlite3.connect(DB)
row = conn.execute(
    "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
    (pair_id,)
).fetchone()

if row is None:
    raise RuntimeError("No two-view geometry found for this image pair")

num_rows, num_cols, blob = row
matches = np.frombuffer(blob, dtype=np.uint32).reshape(num_rows, num_cols)

print(f"Verified matches: {len(matches)}")
print(f"Match array shape: {matches.shape}")

# COLMAP stores matches as feature-index pairs.
# Check whether a feature in either image participates in multiple matches.
counts1 = Counter(matches[:, 0].tolist())
counts2 = Counter(matches[:, 1].tolist())

reused1 = {idx: count for idx, count in counts1.items() if count > 1}
reused2 = {idx: count for idx, count in counts2.items() if count > 1}

print("\n===== FEATURE INDEX REUSE =====")
print(f"Unique features in image 344: {len(counts1)}")
print(f"Unique features in image 348: {len(counts2)}")
print(f"Reused features in image 344: {len(reused1)}")
print(f"Reused features in image 348: {len(reused2)}")

print("\nImage 344 reused feature indices:")
for idx, count in sorted(reused1.items()):
    print(f"  {idx}: {count} matches")

print("\nImage 348 reused feature indices:")
for idx, count in sorted(reused2.items()):
    print(f"  {idx}: {count} matches")

print("\n===== MATCHES INVOLVING REUSED FEATURES =====")
for i, (idx1, idx2) in enumerate(matches):
    if counts1[idx1] > 1 or counts2[idx2] > 1:
        print(
            f"{i:2d}: {idx1:4d} -> {idx2:4d}"
            f"  (degrees {counts1[idx1]}, {counts2[idx2]})"
        )

print("\n===== ONE-TO-ONE MATCH COUNT =====")
print("Matches:", len(matches))
print("Unique image-344 indices:", len(counts1))
print("Unique image-348 indices:", len(counts2))
print(
    "Matches with both endpoints unique:",
    sum(counts1[a] == 1 and counts2[b] == 1 for a, b in matches)
)

conn.close()
