import sqlite3
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = (
    "data/01_peanuts_light/reconstruction/"
    "late_pair_angle_05/output/0"
)

IMAGE1_ID = 344
IMAGE2_ID = 348

# Read verified matches from the database.
con = sqlite3.connect(DB)

pair_id = IMAGE1_ID * 2147483647 + IMAGE2_ID

row = con.execute(
    "SELECT rows, cols, data FROM two_view_geometries "
    "WHERE pair_id = ?",
    (pair_id,),
).fetchone()

if row is None:
    raise RuntimeError("Could not find the image pair in the database")

rows, cols, blob = row
matches = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)

con.close()

# Load final reconstruction.
rec = pycolmap.Reconstruction(MODEL)

image1 = rec.image(IMAGE1_ID)
image2 = rec.image(IMAGE2_ID)

# Collect the feature-index pairs represented by final 3D tracks.
surviving = set()

for point3D in rec.points3D.values():
    observations = {
        (element.image_id, element.point2D_idx)
        for element in point3D.track.elements
    }

    idx1 = [
        idx for image_id, idx in observations
        if image_id == IMAGE1_ID
    ]
    idx2 = [
        idx for image_id, idx in observations
        if image_id == IMAGE2_ID
    ]

    if len(idx1) == 1 and len(idx2) == 1:
        surviving.add((idx1[0], idx2[0]))

print("DATABASE MATCHES:", len(matches))
print("SURVIVING TRACKS:", len(surviving))

print("\nMATCH STATUS")
print("-" * 65)

for idx1, idx2 in matches:
    pair = (int(idx1), int(idx2))

    status = "SURVIVED" if pair in surviving else "REMOVED"

    xy1 = image1.points2D[int(idx1)].xy
    xy2 = image2.points2D[int(idx2)].xy

    print(
        f"{idx1:4d}->{idx2:<4d} "
        f"{status:8s} "
        f"xy1=({xy1[0]:7.2f},{xy1[1]:7.2f}) "
        f"xy2=({xy2[0]:7.2f},{xy2[1]:7.2f})"
    )

print("\nSUMMARY")
print("Surviving database matches:", len(surviving))
print("Missing database matches:", len(matches) - len(surviving))
print("Final 3D points:", rec.num_points3D())
