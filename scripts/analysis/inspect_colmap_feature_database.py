import sqlite3
import h5py
import numpy as np
from pathlib import Path

ROOT = Path("data/01_peanuts_light")
DB_PATH = ROOT / "reconstruction/calibrated/database.db"
H5_PATH = ROOT / "hloc/map_superpoint.h5"
IMAGE_NAME = "frame_0000000540.png"

con = sqlite3.connect(DB_PATH)
cur = con.cursor()

print("=== DATABASE TABLES ===")
tables = cur.execute("""
    SELECT name FROM sqlite_master
    WHERE type='table'
    ORDER BY name
""").fetchall()

for (name,) in tables:
    print(name)

print("\n=== DATABASE IMAGE ===")
row = cur.execute(
    "SELECT image_id, name FROM images WHERE name = ?",
    (IMAGE_NAME,)
).fetchone()

if row is None:
    raise RuntimeError(f"{IMAGE_NAME} not found in database")

image_id, name = row
print("Image ID:", image_id)
print("Image name:", name)

print("\n=== COLMAP KEYPOINTS ===")
row = cur.execute(
    "SELECT rows, cols, length(data) FROM keypoints WHERE image_id = ?",
    (image_id,)
).fetchone()

if row:
    rows, cols, nbytes = row
    print("Rows:", rows)
    print("Columns:", cols)
    print("Blob bytes:", nbytes)
    print("Expected float32 bytes:", rows * cols * 4)
else:
    print("No keypoints stored")

print("\n=== COLMAP DESCRIPTORS ===")
row = cur.execute(
    "SELECT rows, cols, length(data) FROM descriptors WHERE image_id = ?",
    (image_id,)
).fetchone()

if row:
    print("Rows:", row[0])
    print("Columns:", row[1])
    print("Blob bytes:", row[2])
else:
    print("No descriptors stored")

con.close()

print("\n=== HLOC SUPERPOINT FEATURES ===")
with h5py.File(H5_PATH, "r") as f:
    group = f[IMAGE_NAME]

    for key in group.keys():
        arr = np.asarray(group[key])
        print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

    print("\nHLoc keypoint count:", len(group["keypoints"]))
