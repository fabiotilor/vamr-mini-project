import sqlite3
import numpy as np

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"

conn = sqlite3.connect(DB)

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

def load_keypoints(image_id):
    row = conn.execute(
        "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
        (image_id,)
    ).fetchone()
    return np.frombuffer(
        row[2], dtype=np.float32
    ).reshape(row[0], row[1])[:, :2]

xy1 = load_keypoints(id1)
xy2 = load_keypoints(id2)

pair_id = min(id1, id2) * 2147483647 + max(id1, id2)
row = conn.execute(
    "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
    (pair_id,)
).fetchone()

matches = np.frombuffer(
    row[2], dtype=np.uint32
).reshape(row[0], row[1])

if id1 > id2:
    matches = matches[:, ::-1]

print("DUPLICATE / NEAR-DUPLICATE KEYPOINTS")
for label, xy in [("1715", xy1), ("1735", xy2)]:
    print(f"\nFrame {label}:")
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            d = np.linalg.norm(xy[i] - xy[j])
            if d < 1.0:
                print(
                    f"  features {i}, {j}: "
                    f"distance={d:.6f}px, "
                    f"coords={xy[i]}, {xy[j]}"
                )

print("\nTHE NINE TRIANGULATED MATCHES")
retained = [
    (35, 21), (142, 134), (156, 148),
    (159, 157), (160, 158), (186, 151),
    (187, 150), (203, 174), (221, 180)
]

for a, b in retained:
    print(
        f"  {a:3d} -> {b:3d} | "
        f"1715={xy1[a]} | 1735={xy2[b]} | "
        f"pixel displacement={np.linalg.norm(xy1[a]-xy2[b]):.2f}"
    )

print("\nALL 51 MATCHES: FIRST 20")
for a, b in matches[:20]:
    print(
        f"  {a:3d} -> {b:3d} | "
        f"1715={xy1[a]} | 1735={xy2[b]}"
    )

conn.close()
