import sqlite3
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = "data/01_peanuts_light/reconstruction/calibrated/sparse/1"

conn = sqlite3.connect(DB)
rec = pycolmap.Reconstruction(MODEL)

registered_ids = set(rec.images.keys())

def get_image_id(frame):
    name = f"frame_{frame:010d}.png"
    row = conn.execute(
        "SELECT image_id FROM images WHERE name=?", (name,)
    ).fetchone()
    return row[0] if row else None

def get_support(target_frame):
    target_id = get_image_id(target_frame)
    if target_id is None:
        return None

    support = {}

    for other in rec.images.values():
        other_id = other.image_id

        pair_id = min(target_id, other_id) * 2147483647 + max(target_id, other_id)

        row = conn.execute(
            "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
            (pair_id,)
        ).fetchone()

        if row is None or row[2] is None or row[0] == 0:
            continue

        matches = np.frombuffer(
            row[2], dtype=np.uint32
        ).reshape(row[0], row[1])

        # Orient columns as [target feature, registered feature].
        if target_id > other_id:
            matches = matches[:, ::-1]

        for target_idx, other_idx in matches:
            p = other.points2D[int(other_idx)]
            if p.has_point3D():
                support.setdefault(
                    p.point3D_id, set()
                ).add(int(target_idx))

    return support

print("FRAME  UNIQUE_3D  OBSERVATIONS  X_RANGE       Y_RANGE")
print("-" * 65)

results = []

for frame in range(1715, 1857, 5):
    support = get_support(frame)
    if support is None:
        continue

    unique = len(support)
    observations = sum(len(v) for v in support.values())

    indices = sorted({
        idx for values in support.values() for idx in values
    })

    if indices:
        name = f"frame_{frame:010d}.png"
        row = conn.execute(
            "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
            (get_image_id(frame),)
        ).fetchone()

        xy = np.frombuffer(
            row[2], dtype=np.float32
        ).reshape(row[0], row[1])[:, :2]

        pts = xy[indices]
        xr = f"{pts[:,0].min():.0f}-{pts[:,0].max():.0f}"
        yr = f"{pts[:,1].min():.0f}-{pts[:,1].max():.0f}"
    else:
        xr = yr = "-"

    results.append((frame, unique, observations))
    print(
        f"{frame:5d}  {unique:9d}  {observations:12d}  "
        f"{xr:>11s}  {yr:>11s}"
    )

print("\nTOP 10 FRAMES BY UNIQUE 3D SUPPORT")
for frame, unique, observations in sorted(
    results, key=lambda x: x[1], reverse=True
)[:10]:
    print(
        f"Frame {frame}: {unique} unique 3D points, "
        f"{observations} observations"
    )

conn.close()
