import sqlite3
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"

MODELS = {
    "conservative_1.5": (
        "data/01_peanuts_light/reconstruction/"
        "late_pair_angle_05/output/0"
    ),
    "inclusive_0.5": (
        "data/01_peanuts_light/reconstruction/"
        "late_pair_angle_05_filter_05/output/0"
    ),
}

IMAGE1_ID = 344
IMAGE2_ID = 348

con = sqlite3.connect(DB)

pair_id = IMAGE1_ID * 2147483647 + IMAGE2_ID

row = con.execute(
    """
    SELECT rows, cols, data
    FROM two_view_geometries
    WHERE pair_id = ?
    """,
    (pair_id,),
).fetchone()

con.close()

if row is None:
    raise RuntimeError("Image pair not found in database")

rows, cols, blob = row
matches = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)

print("DATABASE MATCHES:", len(matches))

def extract_tracks(model_path):
    rec = pycolmap.Reconstruction(model_path)

    image1 = rec.image(IMAGE1_ID)
    image2 = rec.image(IMAGE2_ID)

    tracks = {}

    for point_id, point in rec.points3D.items():
        observations = {}

        for element in point.track.elements:
            observations[element.image_id] = element.point2D_idx

        if IMAGE1_ID not in observations or IMAGE2_ID not in observations:
            continue

        key = (
            observations[IMAGE1_ID],
            observations[IMAGE2_ID],
        )

        kp1 = np.asarray(image1.points2D[key[0]].xy)
        kp2 = np.asarray(image2.points2D[key[1]].xy)

        tracks[key] = {
            "point_id": point_id,
            "xy1": kp1,
            "xy2": kp2,
            "xyz": np.asarray(point.xyz),
            "error": point.error,
        }

    return tracks

results = {}

for name, path in MODELS.items():
    tracks = extract_tracks(path)
    results[name] = tracks

    print(f"\n===== {name} =====")
    print("3D points:", len(tracks))
    print("Unique feature-index pairs:", len(set(tracks)))

    coordinate_pairs = set()

    for item in tracks.values():
        key = (
            tuple(np.round(item["xy1"], 4)),
            tuple(np.round(item["xy2"], 4)),
        )
        coordinate_pairs.add(key)

    print("Unique coordinate pairs:", len(coordinate_pairs))

conservative = results["conservative_1.5"]
inclusive = results["inclusive_0.5"]

extra = set(inclusive) - set(conservative)

print("\n===== ADDITIONAL TRACKS IN INCLUSIVE MODEL =====")
print("Additional tracks:", len(extra))

for key in sorted(extra):
    item = inclusive[key]
    print(
        f"Feature indices {key}: "
        f"error={item['error']:.4f}px, "
        f"xy1={item['xy1']}, "
        f"xy2={item['xy2']}"
    )
