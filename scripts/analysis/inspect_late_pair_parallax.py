import sqlite3
import numpy as np
import cv2
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = "data/01_peanuts_light/reconstruction/calibrated/sparse/1"

conn = sqlite3.connect(DB)
rec = pycolmap.Reconstruction(MODEL)

def get_id(frame):
    name = f"frame_{frame:010d}.png"
    return conn.execute(
        "SELECT image_id FROM images WHERE name=?", (name,)
    ).fetchone()[0]

def get_keypoints(image_id):
    row = conn.execute(
        "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
        (image_id,)
    ).fetchone()
    return np.frombuffer(
        row[2], dtype=np.float32
    ).reshape(row[0], row[1])[:, :2]

# All images use the same calibrated camera.
camera = next(iter(rec.cameras.values()))
p = np.asarray(camera.params)

K = np.array([
    [p[0], 0, p[2]],
    [0, p[1], p[3]],
    [0, 0, 1]
], dtype=np.float64)

dist = p[4:8].astype(np.float64)

pairs = [
    (1710, 1715),
    (1715, 1720),
    (1715, 1735),
    (1725, 1730),
]

print("PAIR       MATCHES  CONFIG  POSE INLIERS  POSITIVE  MED ANGLE  P90")
print("-" * 75)

for a, b in pairs:
    ia, ib = get_id(a), get_id(b)
    pair_id = min(ia, ib) * 2147483647 + max(ia, ib)

    row = conn.execute("""
        SELECT rows, cols, data, config, E
        FROM two_view_geometries WHERE pair_id=?
    """, (pair_id,)).fetchone()

    if row is None or row[2] is None or row[4] is None:
        print(f"{a}-{b}: missing geometry")
        continue

    n, cols, blob, config, E_blob = row
    matches = np.frombuffer(
        blob, dtype=np.uint32
    ).reshape(n, cols)

    if ia > ib:
        matches = matches[:, ::-1]

    kp1 = get_keypoints(ia)
    kp2 = get_keypoints(ib)

    pts1 = kp1[matches[:, 0]].astype(np.float64).reshape(-1, 1, 2)
    pts2 = kp2[matches[:, 1]].astype(np.float64).reshape(-1, 1, 2)

    # Convert distorted pixel coordinates to normalized camera coordinates.
    pts1 = cv2.undistortPoints(pts1, K, dist).reshape(-1, 2)
    pts2 = cv2.undistortPoints(pts2, K, dist).reshape(-1, 2)

    E = np.frombuffer(E_blob, dtype=np.float64).reshape(3, 3)

    # Recover relative pose and cheirality-consistent inliers.
    count, R, t, mask = cv2.recoverPose(
        E, pts1, pts2, np.eye(3)
    )

    selected1 = pts1[mask.ravel() > 0]
    selected2 = pts2[mask.ravel() > 0]

    if len(selected1) == 0:
        print(f"{a}-{b}: no pose inliers")
        continue

    P1 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = np.hstack((R, t))

    X4 = cv2.triangulatePoints(
        P1, P2,
        selected1.T,
        selected2.T
    )

    X = (X4[:3] / X4[3]).T

    depth1 = X[:, 2]
    X2 = (R @ X.T + t).T
    depth2 = X2[:, 2]

    valid = (depth1 > 0) & (depth2 > 0)
    X = X[valid]

    if len(X) == 0:
        print(f"{a}-{b}: no positive-depth triangulations")
        continue

    # Camera centers in the first camera's coordinate system.
    C1 = np.zeros(3)
    C2 = (-R.T @ t).reshape(3)

    v1 = X - C1
    v2 = X - C2

    cosines = np.sum(v1 * v2, axis=1) / (
        np.linalg.norm(v1, axis=1) *
        np.linalg.norm(v2, axis=1)
    )

    angles = np.degrees(
        np.arccos(np.clip(cosines, -1, 1))
    )

    print(
        f"{a}-{b}  {n:7d}  {config:6d}  {count:12d}  "
        f"{len(X):8d}  {np.median(angles):9.3f}°  "
        f"{np.percentile(angles,90):5.3f}°"
    )

conn.close()
