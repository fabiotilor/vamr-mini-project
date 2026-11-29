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

# ------------------------------------------------------------
# Load database geometry and feature correspondences
# ------------------------------------------------------------

conn = sqlite3.connect(DB)

image_info = dict(conn.execute(
    "SELECT name, image_id FROM images WHERE name IN (?, ?)",
    NAMES
))

# COLMAP stores pair geometry in ascending image-ID order.
name1, name2 = sorted(NAMES, key=lambda n: image_info[n])
id1, id2 = image_info[name1], image_info[name2]

pair_id = min(id1, id2) * 2147483647 + max(id1, id2)

row = conn.execute("""
    SELECT rows, cols, data, E
    FROM two_view_geometries
    WHERE pair_id=?
""", (pair_id,)).fetchone()

if row is None:
    raise RuntimeError("No verified two-view geometry found.")

rows, cols, match_blob, E_blob = row

matches = np.frombuffer(match_blob, dtype=np.uint32).reshape(rows, cols)
E = np.frombuffer(E_blob, dtype=np.float64).reshape(3, 3)

def load_keypoints(image_id):
    row = conn.execute(
        "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
        (image_id,)
    ).fetchone()

    if row is None:
        raise RuntimeError(f"No keypoints for image ID {image_id}")

    r, c, blob = row
    return np.frombuffer(blob, dtype=np.float32).reshape(r, c)[:, :2]

kp1 = load_keypoints(id1)
kp2 = load_keypoints(id2)

points1 = kp1[matches[:, 0]].astype(np.float64)
points2 = kp2[matches[:, 1]].astype(np.float64)

conn.close()

# ------------------------------------------------------------
# Load fixed camera calibration
# ------------------------------------------------------------

rec = pycolmap.Reconstruction(MODEL)

im1 = rec.images[id1]
im2 = rec.images[id2]

camera = rec.cameras[im1.camera_id]
params = np.asarray(camera.params)

fx, fy, cx, cy = params[:4]
dist = params[4:]

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0,  0,  1]
], dtype=np.float64)

# Convert pixel coordinates to normalized camera coordinates.
p1 = cv2.undistortPoints(
    points1.reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

p2 = cv2.undistortPoints(
    points2.reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

# ------------------------------------------------------------
# Decompose E and test all four possible poses
# ------------------------------------------------------------

R_a, R_b, t = cv2.decomposeEssentialMat(E)

P1 = np.column_stack((np.eye(3), np.zeros(3)))

candidates = []

for rotation_idx, R in enumerate([R_a, R_b]):
    for sign in [1, -1]:
        t_candidate = sign * t.reshape(3)

        P2 = np.column_stack((R, t_candidate))

        X_h = cv2.triangulatePoints(
            P1, P2, p1.T, p2.T
        )

        X = (X_h[:3] / X_h[3]).T
        X2 = (R @ X.T + t_candidate[:, None]).T

        positive = (X[:, 2] > 0) & (X2[:, 2] > 0)

        candidates.append((
            int(positive.sum()),
            rotation_idx,
            sign,
            R,
            t_candidate,
            X,
            X2,
        ))

candidates.sort(key=lambda x: x[0], reverse=True)

print("IMAGE ORDER")
print(name1, "ID:", id1)
print(name2, "ID:", id2)

print("\nDATABASE GEOMETRY")
print("Verified matches:", len(matches))
print("Essential matrix:\n", E)

print("\nCHEIRALITY TEST")
for count, ridx, sign, *_ in candidates:
    print(
        f"Rotation {ridx + 1}, translation sign {sign:+d}: "
        f"{count}/{len(matches)} points in front"
    )

best = candidates[0]
positive_count, _, _, R_db, t_db, X, X2 = best

print("\nSELECTED DATABASE POSE")
print("R:\n", R_db)
print("t direction:", t_db / np.linalg.norm(t_db))
print("Positive-depth points:", positive_count)

# ------------------------------------------------------------
# Compare against the fixed-camera mapper reconstruction
# ------------------------------------------------------------

T1 = im1.cam_from_world()
T2 = im2.cam_from_world()

R1 = np.asarray(T1.rotation.matrix())
R2 = np.asarray(T2.rotation.matrix())

translation1 = np.asarray(T1.translation)
translation2 = np.asarray(T2.translation)

R_model = R2 @ R1.T
t_model = translation2 - R_model @ translation1

def rotation_error_deg(A, B):
    relative = A @ B.T
    cosine = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cosine))

def direction_error_deg(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    cosine = np.clip(np.dot(a, b), -1, 1)
    return np.degrees(np.arccos(cosine))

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

# ------------------------------------------------------------
# Reprojection errors under the recovered database pose
# ------------------------------------------------------------

projected1 = X[:, :2] / X[:, 2:3]
projected2 = X2[:, :2] / X2[:, 2:3]

err1 = np.linalg.norm(projected1 - p1, axis=1)
err2 = np.linalg.norm(projected2 - p2, axis=1)
max_err = np.maximum(err1, err2)

print("\nDATABASE-POSE TRIANGULATION")
print("Median max reprojection error:", np.median(max_err))
print("P90 max reprojection error:", np.percentile(max_err, 90))
print("Under 1 px:", np.sum(max_err < 1))
print("Under 2 px:", np.sum(max_err < 2))
print("Under 4 px:", np.sum(max_err < 4))

print("\nPER-MATCH RESULTS")
for i, (m, angle_error) in enumerate(zip(matches, max_err)):
    print(
        f"{i:2d}: {m[0]:3d}->{m[1]:3d} "
        f"max reprojection error={angle_error:.3f}px "
        f"positive_depth={bool((X[i, 2] > 0) and (X2[i, 2] > 0))}"
    )
