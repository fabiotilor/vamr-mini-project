import sqlite3
import cv2
import numpy as np

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"

NAMES = [
    "frame_0000001715.png",
    "frame_0000001735.png",
]

conn = sqlite3.connect(DB)

ids = dict(conn.execute(
    "SELECT name, image_id FROM images WHERE name IN (?, ?)", NAMES
))

name1, name2 = sorted(NAMES, key=lambda n: ids[n])
id1, id2 = ids[name1], ids[name2]

pair_id = min(id1, id2) * 2147483647 + max(id1, id2)

rows, cols, match_blob, E_blob = conn.execute("""
    SELECT rows, cols, data, E
    FROM two_view_geometries
    WHERE pair_id=?
""", (pair_id,)).fetchone()

matches = np.frombuffer(match_blob, np.uint32).reshape(rows, cols)
E = np.frombuffer(E_blob, np.float64).reshape(3, 3)

def keypoints(image_id):
    r, c, blob = conn.execute(
        "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
        (image_id,)
    ).fetchone()
    return np.frombuffer(blob, np.float32).reshape(r, c)[:, :2]

kp1 = keypoints(id1)
kp2 = keypoints(id2)
conn.close()

# Original calibrated camera
params = np.array([
    766.536025, 767.574946,
    291.050351, 227.406048,
    -0.369659135, 0.174140340,
    0.00391524502, 0.00366668742
])

K = np.array([
    [params[0], 0, params[2]],
    [0, params[1], params[3]],
    [0, 0, 1]
])

dist = params[4:]

p1 = kp1[matches[:, 0]].astype(np.float64)
p2 = kp2[matches[:, 1]].astype(np.float64)

p1 = cv2.undistortPoints(
    p1.reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

p2 = cv2.undistortPoints(
    p2.reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

R_a, R_b, t = cv2.decomposeEssentialMat(E)

P1 = np.column_stack((np.eye(3), np.zeros(3)))

candidates = []

for R in [R_a, R_b]:
    for sign in [1, -1]:
        tc = sign * t.reshape(3)
        P2 = np.column_stack((R, tc))

        Xh = cv2.triangulatePoints(P1, P2, p1.T, p2.T)
        X = (Xh[:3] / Xh[3]).T
        X2 = (R @ X.T + tc[:, None]).T

        valid = (X[:, 2] > 0) & (X2[:, 2] > 0)
        candidates.append((valid.sum(), R, tc, X, X2))

_, R, t, X, X2 = max(candidates, key=lambda x: x[0])

# Angle between the two viewing rays, expressed in camera 1.
ray1 = X / np.linalg.norm(X, axis=1, keepdims=True)
ray2_cam1 = (R.T @ X2.T).T
ray2_cam1 /= np.linalg.norm(ray2_cam1, axis=1, keepdims=True)

cosines = np.sum(ray1 * ray2_cam1, axis=1)
angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))

print("TRIANGULATION ANGLES UNDER DATABASE POSE")
print("Matches:", len(matches))
print("Median:", np.median(angles))
print("P10:", np.percentile(angles, 10))
print("Minimum:", np.min(angles))
print()

for threshold in [1, 1.5, 2, 2.5, 3, 4, 5, 10, 16]:
    print(
        f"Below {threshold:4.1f} degrees: "
        f"{np.sum(angles < threshold):2d} "
        f"/ {len(angles)}"
    )

print("\nINDIVIDUAL MATCHES")
for i, (m, angle) in enumerate(zip(matches, angles)):
    print(
        f"{i:2d}: {m[0]:3d}->{m[1]:3d} "
        f"angle={angle:.3f} deg"
    )

# Count unique coordinate pairs, collapsing duplicate keypoints.
unique = {}

for i, (a, b) in enumerate(matches):
    key = (
        tuple(np.round(kp1[a], 3)),
        tuple(np.round(kp2[b], 3))
    )
    unique.setdefault(key, []).append(i)

unique_angles = np.array([
    angles[indices[0]] for indices in unique.values()
])

print("\nUNIQUE COORDINATE PAIRS:", len(unique))
for threshold in [1, 1.5, 2, 2.5, 3, 4, 5]:
    print(
        f"Unique pairs below {threshold:4.1f} degrees: "
        f"{np.sum(unique_angles < threshold):2d}"
    )
