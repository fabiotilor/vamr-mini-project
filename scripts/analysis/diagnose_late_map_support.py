import sqlite3
import numpy as np
import pycolmap

ROOT = "data/01_peanuts_light/reconstruction/calibrated"
DB = f"{ROOT}/database.db"
MODEL = f"{ROOT}/sparse/1"
MAX_IMAGE_ID = 2147483647

rec = pycolmap.Reconstruction(MODEL)
registered = {im.name: im for im in rec.images.values()}

con = sqlite3.connect(DB)
image_rows = con.execute(
    "SELECT image_id, name FROM images"
).fetchall()

id_to_name = {i: n for i, n in image_rows}
name_to_id = {n: i for i, n in image_rows}
registered_ids = {name_to_id[n] for n in registered}

print(
    f"{'FRAME':>5} {'NEIGHBOURS':>11} {'MATCHES':>9} "
    f"{'SUPPORTED':>11} {'UNIQUE 3D':>10}"
)
print("-" * 54)

for image_id, name in sorted(image_rows):
    try:
        frame = int(name.split("_")[1].split(".")[0])
    except (IndexError, ValueError):
        continue

    if not 1715 <= frame <= 1856 or name in registered:
        continue

    neighbours = 0
    total_matches = 0
    total_supported = 0
    all_point_ids = set()

    for reg_id in registered_ids:
        lo, hi = sorted((image_id, reg_id))
        pair_id = lo * MAX_IMAGE_ID + hi

        row = con.execute(
            """
            SELECT rows, cols, data
            FROM two_view_geometries
            WHERE pair_id = ?
            """,
            (pair_id,)
        ).fetchone()

        if row is None:
            continue

        nrows, ncols, blob = row

        if blob is None or nrows is None or ncols is None or nrows == 0:
            continue

        matches = np.frombuffer(
            blob, dtype=np.uint32
        ).reshape(nrows, ncols)

        reg_name = id_to_name[reg_id]
        reg_image = registered[reg_name]
        reg_col = 0 if reg_id == lo else 1

        neighbours += 1
        total_matches += nrows

        for kp_idx in matches[:, reg_col]:
            kp_idx = int(kp_idx)

            if kp_idx >= len(reg_image.points2D):
                continue

            p2d = reg_image.points2D[kp_idx]

            if p2d.has_point3D():
                total_supported += 1
                all_point_ids.add(p2d.point3D_id)

    print(
        f"{frame:5d} {neighbours:11d} {total_matches:9d} "
        f"{total_supported:11d} {len(all_point_ids):10d}"
    )

con.close()
