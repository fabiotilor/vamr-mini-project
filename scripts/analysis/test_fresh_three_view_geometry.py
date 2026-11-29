import sqlite3
import numpy as np
import cv2
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = "data/01_peanuts_light/reconstruction/transition_angle4_test/output/0"

frames = [1670, 1675, 1680]
names = [f"frame_{f:010d}.png" for f in frames]

conn = sqlite3.connect(DB)
rec = pycolmap.Reconstruction(MODEL)

image_ids = {}
keypoints = {}

for frame, name in zip(frames, names):
    image_id = conn.execute(
        "SELECT image_id FROM images WHERE name=?", (name,)
    ).fetchone()[0]
    image_ids[frame] = image_id

    rows, cols, data = conn.execute(
        "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
        (image_id,)
    ).fetchone()

    keypoints[frame] = np.frombuffer(
        data, dtype=np.float32
    ).reshape(rows, cols)[:, :2]

def get_matches(a, b):
    id1, id2 = image_ids[a], image_ids[b]
    pair_id = min(id1, id2) * 2147483647 + max(id1, id2)

    rows, cols, data = conn.execute(
        "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
        (pair_id,)
    ).fetchone()

    matches = np.frombuffer(
        data, dtype=np.uint32
    ).reshape(rows, cols)

    if id1 > id2:
        matches = matches[:, ::-1]

    return matches

def get_image(frame):
    name = f"frame_{frame:010d}.png"
    return next(im for im in rec.images.values() if im.name == name)

def pose(frame):
    im = get_image(frame)
    R = np.asarray(im.cam_from_world().rotation.matrix())
    t = np.asarray(im.cam_from_world().translation)
    return R, t

camera = next(iter(rec.cameras.values()))
fx, fy, cx, cy, k1, k2, p1, p2 = camera.params

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=np.float64)

dist = np.array([k1, k2, p1, p2], dtype=np.float64)

m01 = get_matches(1670, 1675)
m12 = get_matches(1675, 1680)

# Correct orientation:
# map01: middle-frame feature -> first-frame feature
# map12: middle-frame feature -> last-frame feature
map01 = {int(j): int(i) for i, j in m01}
map12 = {int(i): int(j) for i, j in m12}

shared = sorted(set(map01) & set(map12))

tracks = np.array([
    [map01[j], j, map12[j]]
    for j in shared
], dtype=np.int32)

print("Three-view tracks:", len(tracks))

for col, frame in enumerate(frames):
    assert np.all(tracks[:, col] < len(keypoints[frame])), (
        f"Invalid feature indices for frame {frame}"
    )

R1, t1 = pose(1670)
R2, t2 = pose(1675)
R3, t3 = pose(1680)

R21 = R2 @ R1.T
t21 = t2 - R21 @ t1

R31 = R3 @ R1.T
t31 = t3 - R31 @ t1

pts = {}
for frame in frames:
    pts[frame] = cv2.undistortPoints(
        keypoints[frame].reshape(-1, 1, 2).astype(np.float64),
        K, dist
    ).reshape(-1, 2)

xy1 = pts[1670][tracks[:, 0]]
xy2 = pts[1675][tracks[:, 1]]

P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = np.hstack([R21, t21.reshape(3, 1)])

Xh = cv2.triangulatePoints(P1, P2, xy1.T, xy2.T)

valid_w = np.abs(Xh[3]) > 1e-10
X = (Xh[:3, valid_w] / Xh[3, valid_w]).T
valid_tracks = tracks[valid_w]

X2 = (R21 @ X.T + t21.reshape(3, 1)).T
X3 = (R31 @ X.T + t31.reshape(3, 1)).T

positive = (
    (X[:, 2] > 0) &
    (X2[:, 2] > 0) &
    (X3[:, 2] > 0)
)

def project(Xcam):
    projected, _ = cv2.projectPoints(
        Xcam.reshape(-1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        K,
        dist
    )
    return projected.reshape(-1, 2)

errors = {}

for frame, Xcam, col in [
    (1670, X, 0),
    (1675, X2, 1),
    (1680, X3, 2)
]:
    projected = project(Xcam)
    observed = keypoints[frame][valid_tracks[:, col]]
    errors[frame] = np.linalg.norm(projected - observed, axis=1)

print("\n===== THREE-VIEW TRIANGULATION =====")
print("Triangulated:", len(X))
print("Positive depth in all cameras:", int(positive.sum()))

for frame in frames:
    e = errors[frame][positive]
    if len(e):
        print(
            f"Frame {frame}: median={np.median(e):.3f}px, "
            f"P90={np.percentile(e, 90):.3f}px, "
            f"mean={np.mean(e):.3f}px"
        )

print("\n===== REPROJECTION CONSISTENCY =====")
for threshold in [2, 4, 8, 12]:
    good = positive.copy()
    for frame in frames:
        good &= errors[frame] < threshold
    print(f"All three views below {threshold}px: {int(good.sum())}/{len(X)}")

conn.close()
