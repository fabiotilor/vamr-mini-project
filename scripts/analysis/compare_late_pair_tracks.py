import sqlite3
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = (
    "data/01_peanuts_light/reconstruction/"
    "late_pair_fixed_camera/output/0"
)

conn = sqlite3.connect(DB)
rec = pycolmap.Reconstruction(MODEL)

names = [
    "frame_0000001715.png",
    "frame_0000001735.png",
]

image_ids = {}
for name, image_id in conn.execute(
    "SELECT name, image_id FROM images WHERE name IN (?, ?)", names
):
    image_ids[name] = image_id

id1 = image_ids[names[0]]
id2 = image_ids[names[1]]

pair_id = min(id1, id2) * 2147483647 + max(id1, id2)
row = conn.execute(
    "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
    (pair_id,)
).fetchone()

matches = np.frombuffer(row[2], dtype=np.uint32).reshape(row[0], row[1])

if id1 > id2:
    matches = matches[:, ::-1]

matched_pairs = {tuple(map(int, m)) for m in matches}

# Retrieve image keypoint coordinates from the COLMAP reconstruction.
image1 = rec.images[id1]
image2 = rec.images[id2]

xy1 = np.array([p.xy for p in image1.points2D])
xy2 = np.array([p.xy for p in image2.points2D])

def coord_key(xy):
    return tuple(np.round(xy, 3))

coordinate_pairs = {}
for a, b in matched_pairs:
    key = (coord_key(xy1[a]), coord_key(xy2[b]))
    coordinate_pairs.setdefault(key, []).append((a, b))

retained = {}
for point_id, point in rec.points3D.items():
    idx1 = [
        el.point2D_idx for el in point.track.elements
        if el.image_id == id1
    ]
    idx2 = [
        el.point2D_idx for el in point.track.elements
        if el.image_id == id2
    ]

    if idx1 and idx2:
        retained[(idx1[0], idx2[0])] = point_id

retained_coordinate_pairs = {}
for (a, b), point_id in retained.items():
    key = (coord_key(xy1[a]), coord_key(xy2[b]))
    retained_coordinate_pairs.setdefault(key, []).append(point_id)

print("DATABASE MATCHES")
print("Raw verified matches:", len(matched_pairs))
print("Unique coordinate pairs:", len(coordinate_pairs))
print("Redundant duplicate matches:", len(matched_pairs) - len(coordinate_pairs))

print("\nRECONSTRUCTION")
print("Triangulated tracks:", len(retained))
print("Unique triangulated coordinate pairs:", len(retained_coordinate_pairs))
print("Duplicate triangulated tracks:", len(retained) - len(retained_coordinate_pairs))

print("\nRETAINED TRACKS")
for (a, b), point_id in sorted(retained.items()):
    print(
        f"{a:4d} -> {b:4d} | point {point_id:3d} | "
        f"xy1={xy1[a]} | xy2={xy2[b]}"
    )

print("\nDUPLICATE TRIANGULATED COORDINATE PAIRS")
for key, point_ids in retained_coordinate_pairs.items():
    if len(point_ids) > 1:
        print("Point IDs:", point_ids, "| coordinates:", key)

print("\nVERIFIED MATCHES NOT TRIANGULATED")
not_retained = matched_pairs - set(retained)
print("Count:", len(not_retained))
for a, b in sorted(not_retained):
    print(
        f"{a:4d} -> {b:4d} | "
        f"xy1={xy1[a]} | xy2={xy2[b]}"
    )

conn.close()
