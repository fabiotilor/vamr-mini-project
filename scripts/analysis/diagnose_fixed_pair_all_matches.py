import sqlite3
import cv2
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
rec = pycolmap.Reconstruction(MODEL)

image_ids = {}
for name, image_id in conn.execute(
    "SELECT name, image_id FROM images WHERE name IN (?, ?)", NAMES
):
    image_ids[name] = image_id

id1, id2 = [image_ids[name] for name in NAMES]

pair_id = min(id1, id2) * 2147483647 + max(id1, id2)
row = conn.execute(
    "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
    (pair_id,)
).fetchone()

matches = np.frombuffer(row[2], dtype=np.uint32).reshape(row[0], row[1])
if id1 > id2:
    matches = matches[:, ::-1]

im1, im2 = rec.images[id1], rec.images[id2]
xy1 = np.array([p.xy for p in im1.points2D], dtype=np.float64)
xy2 = np.array([p.xy for p in im2.points2D], dtype=np.float64)

camera = rec.cameras[im1.camera_id]
params = np.asarray(camera.params)
fx, fy, cx, cy, k1, k2, p1, p2 = params

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1],
], dtype=np.float64)

dist = np.array([k1, k2, p1, p2], dtype=np.float64)

# Collapse duplicate keypoint detections into unique coordinate pairs.
def key(x):
    return tuple(np.round(x, 3))

unique = {}
for a, b in matches:
    a, b = int(a), int(b)
    unique.setdefault((key(xy1[a]), key(xy2[b])), (a, b))

pairs = list(unique.values())

# Relative transformation from camera 1 coordinates to camera 2.
T1 = im1.cam_from_world()
T2 = im2.cam_from_world()

R1 = np.asarray(T1.rotation.matrix())
R2 = np.asarray(T2.rotation.matrix())
t1 = np.asarray(T1.translation)
t2 = np.asarray(T2.translation)

R21 = R2 @ R1.T
t21 = t2 - R21 @ t1

# Undistort image coordinates to normalized camera coordinates.
pts1 = np.array([xy1[a] for a, b in pairs], dtype=np.float64).reshape(-1, 1, 2)
pts2 = np.array([xy2[b] for a, b in pairs], dtype=np.float64).reshape(-1, 1, 2)

norm1 = cv2.undistortPoints(pts1, K, dist).reshape(-1, 2)
norm2 = cv2.undistortPoints(pts2, K, dist).reshape(-1, 2)

P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = np.hstack([R21, t21.reshape(3, 1)])

Xh = cv2.triangulatePoints(
    P1, P2, norm1.T, norm2.T
)
X1 = (Xh[:3] / Xh[3]).T
X2 = (R21 @ X1.T + t21.reshape(3, 1)).T

# Reproject into both original distorted images.
zero_rvec = np.zeros(3)
zero_tvec = np.zeros(3)
rvec2, _ = cv2.Rodrigues(R21)

proj1, _ = cv2.projectPoints(X1, zero_rvec, zero_tvec, K, dist)
proj2, _ = cv2.projectPoints(X1, rvec2, t21, K, dist)

proj1 = proj1.reshape(-1, 2)
proj2 = proj2.reshape(-1, 2)

err1 = np.linalg.norm(proj1 - pts1.reshape(-1, 2), axis=1)
err2 = np.linalg.norm(proj2 - pts2.reshape(-1, 2), axis=1)
maxerr = np.maximum(err1, err2)

# Triangulation angle in world coordinates.
C1 = -R1.T @ t1
C2 = -R2.T @ t2

Xworld = (R1.T @ (X1 - t1).T).T
d1 = Xworld - C1
d2 = Xworld - C2

d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
d2 /= np.linalg.norm(d2, axis=1, keepdims=True)

angles = np.degrees(np.arccos(np.clip(
    np.sum(d1 * d2, axis=1), -1, 1
)))

positive = (X1[:, 2] > 0) & (X2[:, 2] > 0)

print("UNIQUE MATCHES:", len(pairs))
print("POSITIVE DEPTH:", positive.sum())
print("NEGATIVE DEPTH:", (~positive).sum())
print("ANGLE < 1 DEG:", (angles < 1).sum())
print("ANGLE < 2 DEG:", (angles < 2).sum())
print("ANGLE < 3 DEG:", (angles < 3).sum())
print("MAX REPROJECTION ERROR < 1 PX:", (maxerr < 1).sum())
print("MAX REPROJECTION ERROR < 2 PX:", (maxerr < 2).sum())
print("MAX REPROJECTION ERROR < 4 PX:", (maxerr < 4).sum())

print("\nALL UNIQUE MATCHES")
print("IDX  FEATURES       POS  ANGLE    ERR1    ERR2    MAXERR")
print("-" * 67)

for i, (a, b) in enumerate(pairs):
    print(
        f"{i:3d}  {a:4d}->{b:<4d}       "
        f"{str(bool(positive[i])):<5s} "
        f"{angles[i]:6.2f} "
        f"{err1[i]:7.2f} "
        f"{err2[i]:7.2f} "
        f"{maxerr[i]:7.2f}"
    )

print("\nSUMMARY FOR POSITIVE-DEPTH POINTS")
mask = positive
if mask.any():
    print("Median angle:", np.median(angles[mask]))
    print("Median max reprojection error:", np.median(maxerr[mask]))
    print("P90 max reprojection error:", np.percentile(maxerr[mask], 90))

conn.close()
