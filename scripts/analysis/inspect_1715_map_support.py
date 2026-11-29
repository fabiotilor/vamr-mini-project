import sqlite3
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = "data/01_peanuts_light/reconstruction/calibrated/sparse/1"

conn = sqlite3.connect(DB)
rec = pycolmap.Reconstruction(MODEL)

def image_id(frame):
    name = f"frame_{frame:010d}.png"
    result = conn.execute(
        "SELECT image_id FROM images WHERE name=?", (name,)
    ).fetchone()
    if result is None:
        raise RuntimeError(f"Image missing from database: {name}")
    return result[0]

target_frame = 1715
target_id = image_id(target_frame)

rows = conn.execute(
    "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
    (target_id,)
).fetchone()

target_xy = np.frombuffer(
    rows[2], dtype=np.float32
).reshape(rows[0], rows[1])[:, :2]

records = {}
all_points = {}

for other in rec.images.values():
    other_frame = int(other.name.split("_")[1].split(".")[0])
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

    # Ensure column 0 refers to the target image.
    if target_id > other_id:
        matches = matches[:, ::-1]

    supported = {}

    for target_idx, other_idx in matches:
        p2d = other.points2D[int(other_idx)]

        if p2d.has_point3D():
            point_id = p2d.point3D_id
            supported.setdefault(point_id, set()).add(int(target_idx))

    records[other_frame] = {
        "matches": len(matches),
        "supported": supported,
    }

print("NEIGHBOUR  MATCHES  SUPPORTED  UNIQUE 3D")
print("-" * 48)

for frame, record in sorted(records.items()):
    supported = record["supported"]
    print(
        f"{frame:9d}  {record['matches']:7d}  "
        f"{sum(map(len, supported.values())):9d}  "
        f"{len(supported):9d}"
    )

    for point_id, indices in supported.items():
        all_points.setdefault(point_id, set()).update(indices)

print("\nAggregate unique 3D points:", len(all_points))

if all_points:
    target_indices = sorted({
        idx
        for indices in all_points.values()
        for idx in indices
    })

    xy = target_xy[target_indices]

    print("Target feature coverage:")
    print(f"  x: {xy[:,0].min():.1f} to {xy[:,0].max():.1f}")
    print(f"  y: {xy[:,1].min():.1f} to {xy[:,1].max():.1f}")

    print("\nGrid occupancy (4 columns x 3 rows):")
    grid = np.zeros((3, 4), dtype=int)

    for x, y in xy:
        col = min(int(x / 160), 3)
        row = min(int(y / 160), 2)
        grid[row, col] += 1

    print(grid)

conn.close()
