import sqlite3
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = (
    "data/01_peanuts_light/reconstruction/"
    "late_pair_fixed_camera/output/0"
)

NAMES = [
    "frame_0000001715.png",
    "frame_0000001735.png",
]

conn = sqlite3.connect(DB)

image_ids = {}
for name, image_id in conn.execute(
    "SELECT name, image_id FROM images WHERE name IN (?, ?)", NAMES
):
    image_ids[name] = image_id

id1, id2 = [image_ids[name] for name in NAMES]
pair_id = min(id1, id2) * 2147483647 + max(id1, id2)

row = conn.execute(
    """
    SELECT config, qvec, tvec
    FROM two_view_geometries
    WHERE pair_id=?
    """,
    (pair_id,)
).fetchone()

config, qblob, tblob = row

q_db = np.frombuffer(qblob, dtype=np.float64)
t_db = np.frombuffer(tblob, dtype=np.float64)

if id1 > id2:
    # Database pose is stored from lower to higher image ID.
    R_db = pycolmap.Rotation3d(q_db).matrix()
    t_db = t_db.copy()
    R_db = R_db.T
    t_db = -R_db @ t_db

else:
    R_db = pycolmap.Rotation3d(q_db).matrix()

rec = pycolmap.Reconstruction(MODEL)
im1 = rec.images[id1]
im2 = rec.images[id2]

T1 = im1.cam_from_world()
T2 = im2.cam_from_world()

R1 = T1.rotation.matrix()
R2 = T2.rotation.matrix()
t1 = np.asarray(T1.translation)
t2 = np.asarray(T2.translation)

R_model = R2 @ R1.T
t_model = t2 - R_model @ t1

def rotation_error_deg(Ra, Rb):
    R = Ra @ Rb.T
    cosine = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cosine))

def direction_error_deg(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))

print("PAIR CONFIG:", config)
print("\nDATABASE RELATIVE POSE")
print("qvec:", q_db)
print("tvec:", t_db)
print("translation norm:", np.linalg.norm(t_db))

print("\nMODEL RELATIVE POSE")
print("translation:", t_model)
print("translation norm:", np.linalg.norm(t_model))

print("\nPOSE COMPARISON")
print(
    "Rotation difference:",
    rotation_error_deg(R_db, R_model),
    "degrees"
)
print(
    "Translation direction difference:",
    direction_error_deg(t_db, t_model),
    "degrees"
)
print(
    "Translation norm ratio (model/database):",
    np.linalg.norm(t_model) / np.linalg.norm(t_db)
)

conn.close()
