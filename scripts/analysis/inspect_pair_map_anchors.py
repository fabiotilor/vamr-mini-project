import sqlite3
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = "data/01_peanuts_light/reconstruction/calibrated/sparse/1"

conn = sqlite3.connect(DB)
rec = pycolmap.Reconstruction(MODEL)

def image_id(frame):
    name = f"frame_{frame:010d}.png"
    return conn.execute(
        "SELECT image_id FROM images WHERE name=?", (name,)
    ).fetchone()[0]

def matches(a, b):
    ia, ib = image_id(a), image_id(b)
    pair_id = min(ia, ib) * 2147483647 + max(ia, ib)

    row = conn.execute(
        "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
        (pair_id,)
    ).fetchone()

    if row is None or row[2] is None or row[0] == 0:
        return np.empty((0, 2), dtype=np.uint32)

    result = np.frombuffer(
        row[2], dtype=np.uint32
    ).reshape(row[0], row[1])

    return result[:, ::-1] if ia > ib else result

def map_support(target_frame):
    target_id = image_id(target_frame)
    support = {}

    for registered in rec.images.values():
        other_frame = int(registered.name.split("_")[1].split(".")[0])
        other_id = registered.image_id

        pair_id = min(target_id, other_id) * 2147483647 + max(target_id, other_id)
        row = conn.execute(
            "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
            (pair_id,)
        ).fetchone()

        if row is None or row[2] is None or row[0] == 0:
            continue

        m = np.frombuffer(
            row[2], dtype=np.uint32
        ).reshape(row[0], row[1])

        # Orient columns as [target feature, registered feature].
        if target_id > other_id:
            m = m[:, ::-1]

        for target_idx, other_idx in m:
            p = registered.points2D[int(other_idx)]
            if p.has_point3D():
                support.setdefault(int(target_idx), set()).add(p.point3D_id)

    return support

support_a = map_support(1715)
support_b = map_support(1735)
pair = matches(1715, 1735)

print("Map-supported features in frame 1715:", len(support_a))
print("Map-supported features in frame 1735:", len(support_b))
print("Verified 1715-1735 matches:", len(pair))

a_anchors = []
b_anchors = []
both_anchors = []

for ia, ib in pair:
    ia, ib = int(ia), int(ib)
    pa = support_a.get(ia, set())
    pb = support_b.get(ib, set())

    if pa:
        a_anchors.append((ia, ib, pa))
    if pb:
        b_anchors.append((ia, ib, pb))
    if pa and pb:
        both_anchors.append((ia, ib, pa, pb))

print("\nPair matches connected to map points:")
print("  Through frame 1715:", len(a_anchors))
print("  Through frame 1735:", len(b_anchors))
print("  Through both frames:", len(both_anchors))

print("\nANCHORS")
for ia, ib, pa in a_anchors:
    print(f"1715 feature {ia:4d} -> 1735 feature {ib:4d} | map IDs {sorted(pa)}")

for ia, ib, pb in b_anchors:
    print(f"1735 feature {ib:4d} <- 1715 feature {ia:4d} | map IDs {sorted(pb)}")

print("\nMATCHES SUPPORTED BY MAP POINTS IN BOTH FRAMES")
for ia, ib, pa, pb in both_anchors:
    print(
        f"{ia} -> {ib}: "
        f"1715 IDs={sorted(pa)}, 1735 IDs={sorted(pb)}, "
        f"common={sorted(pa & pb)}"
    )

conn.close()
