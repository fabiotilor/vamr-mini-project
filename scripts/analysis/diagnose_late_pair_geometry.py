import sqlite3
import cv2
import numpy as np
import pycolmap

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"
MODEL = (
    "data/01_peanuts_light/reconstruction/"
    "late_pair_1715_1735/output/0"
)

conn = sqlite3.connect(DB)
rec = pycolmap.Reconstruction(MODEL)

names = [
    "frame_0000001715.png",
    "frame_0000001735.png",
]

ids = {}
for name, image_id in conn.execute(
    "SELECT name, image_id FROM images WHERE name IN (?, ?)", names
):
    ids[name] = image_id

id1, id2 = ids[names[0]], ids[names[1]]
im1, im2 = rec.images[id1], rec.images[id2]

def load_keypoints(image_id):
    rows, cols, data = conn.execute(
        "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
        (image_id,)
    ).fetchone()
    return np.frombuffer(data, dtype=np.float32).reshape(rows, cols)[:, :2]

xy1 = load_keypoints(id1)
xy2 = load_keypoints(id2)

pair_id = min(id1, id2) * 2147483647 + max(id1, id2)
rows, cols, data = conn.execute(
    "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
    (pair_id,)
).fetchone()

matches = np.frombuffer(data, dtype=np.uint32).reshape(rows, cols)
if id1 > id2:
    matches = matches[:, ::-1]

# Collapse matches with exactly duplicated image coordinates.
unique = {}
for a, b in matches:
    a, b = int(a), int(b)
    key = (
        tuple(np.round(xy1[a], 5)),
        tuple(np.round(xy2[b], 5))
    )
    unique.setdefault(key, (a, b))

pairs = list(unique.values())

# Camera intrinsics and distortion.
camera = rec.cameras[im1.camera_id]
p = np.asarray(camera.params)

print("CAMERA")
print("Model:", camera.model_name)
print("Parameters:", p)

fx, fy, cx, cy = p[:4]
K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=np.float64)

dist = np.array(p[4:8], dtype=np.float64)

# Relative pose from the reconstructed two-image model.
pose1 = im1.cam_from_world()
pose2 = im2.cam_from_world()

R1 = np.asarray(pose1.rotation.matrix())
t1 = np.asarray(pose1.translation)
R2 = np.asarray(pose2.rotation.matrix())
t2 = np.asarray(pose2.translation)

R = R2 @ R1.T
t = t2 - R @ t1

print("\nRELATIVE POSE")
print("Rotation determinant:", np.linalg.det(R))
print("Translation norm:", np.linalg.norm(t))

pts1 = np.asarray([xy1[a] for a, b in pairs], dtype=np.float64)
pts2 = np.asarray([xy2[b] for a, b in pairs], dtype=np.float64)

# Undistort to normalized camera coordinates.
n1 = cv2.undistortPoints(
    pts1.reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

n2 = cv2.undistortPoints(
    pts2.reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = np.hstack([R, t.reshape(3, 1)])

Xh = cv2.triangulatePoints(P1, P2, n1.T, n2.T)
X = (Xh[:3] / Xh[3]).T

X2 = (R @ X.T + t.reshape(3, 1)).T

positive = (X[:, 2] > 0) & (X2[:, 2] > 0)

# Triangulation angle between viewing rays, expressed in camera 1.
rays1 = np.column_stack([n1, np.ones(len(n1))])
rays2 = np.column_stack([n2, np.ones(len(n2))])
rays2_in_cam1 = (R.T @ rays2.T).T

rays1 /= np.linalg.norm(rays1, axis=1, keepdims=True)
rays2_in_cam1 /= np.linalg.norm(
    rays2_in_cam1, axis=1, keepdims=True
)

angles = np.degrees(np.arccos(np.clip(
    np.sum(rays1 * rays2_in_cam1, axis=1), -1, 1
)))

# Reprojection error in pixels.
proj1, _ = cv2.projectPoints(
    X, np.zeros(3), np.zeros(3), K, dist
)
rvec2, _ = cv2.Rodrigues(R)
proj2, _ = cv2.projectPoints(
    X, rvec2, t, K, dist
)

err1 = np.linalg.norm(
    proj1.reshape(-1, 2) - pts1, axis=1
)
err2 = np.linalg.norm(
    proj2.reshape(-1, 2) - pts2, axis=1
)
errors = np.maximum(err1, err2)

print("\nSUMMARY")
print("Distinct coordinate matches:", len(pairs))
print("Positive depth in both cameras:", positive.sum())
print("Median triangulation angle:", np.median(angles))
print("P10 / P90 triangulation angle:",
      np.percentile(angles, 10), np.percentile(angles, 90))
print("Median max reprojection error:", np.median(errors))
print("P90 max reprojection error:", np.percentile(errors, 90))

print("\nCOUNTS BY CRITERION")
for threshold in [0.5, 1, 2, 4, 8]:
    count = positive & (errors < threshold)
    print(f"Positive depth and error < {threshold}px: {count.sum()}")

print("\nPER-CORRESPONDENCE RESULTS")
for i, ((a, b), angle, error, pos) in enumerate(
    zip(pairs, angles, errors, positive)
):
    print(
        f"{a:3d}->{b:3d} | "
        f"angle={angle:7.3f}deg | "
        f"error={error:7.3f}px | "
        f"positive={pos}"
    )

conn.close()
