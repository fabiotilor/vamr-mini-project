import sqlite3
import numpy as np
import cv2

DB = "data/01_peanuts_light/reconstruction/calibrated/database.db"

IMAGE1 = "frame_0000001715.png"
IMAGE2 = "frame_0000001735.png"

# Exact initial pose printed by the instrumented COLMAP mapper.
R = np.array([
    [ 0.998560,  -0.0536483, -0.000060245],
    [ 0.0535331,  0.996342,   0.0666068],
    [-0.00351331,-0.0665141,  0.997779],
], dtype=np.float64)

t = np.array([-0.400440, 0.137564, -0.905938], dtype=np.float64)

con = sqlite3.connect(DB)
cur = con.cursor()

images = {
    name: image_id
    for image_id, name in cur.execute(
        "SELECT image_id, name FROM images"
    )
}

id1 = images[IMAGE1]
id2 = images[IMAGE2]

camera_id = cur.execute(
    "SELECT camera_id FROM images WHERE image_id=?", (id1,)
).fetchone()[0]

model, width, height, params_blob = cur.execute(
    "SELECT model, width, height, params FROM cameras WHERE camera_id=?",
    (camera_id,)
).fetchone()

params = np.frombuffer(params_blob, dtype=np.float64)

print("CAMERA")
print("Model ID:", model)
print("Image size:", width, height)
print("Parameters:", params)

if model != 4:
    raise RuntimeError(
        f"Expected COLMAP OPENCV camera model (ID 4), got {model}"
    )

fx, fy, cx, cy, k1, k2, p1, p2 = params

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1],
], dtype=np.float64)

dist = np.array([k1, k2, p1, p2], dtype=np.float64)

def load_keypoints(image_id):
    rows, cols, blob = cur.execute(
        "SELECT rows, cols, data FROM keypoints WHERE image_id=?",
        (image_id,)
    ).fetchone()

    return np.frombuffer(blob, dtype=np.float32).reshape(rows, cols)[:, :2]

points1 = load_keypoints(id1)
points2 = load_keypoints(id2)

MAX_IMAGE_ID = 2147483647
pair_id = min(id1, id2) * MAX_IMAGE_ID + max(id1, id2)

rows, cols, blob = cur.execute(
    "SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?",
    (pair_id,)
).fetchone()

matches = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)

con.close()

# Convert distorted image coordinates to normalized camera coordinates.
norm1 = cv2.undistortPoints(
    points1[matches[:, 0]].reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

norm2 = cv2.undistortPoints(
    points2[matches[:, 1]].reshape(-1, 1, 2), K, dist
).reshape(-1, 2)

P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = np.hstack([R, t.reshape(3, 1)])

# Triangulate all verified correspondences.
homogeneous = cv2.triangulatePoints(
    P1, P2, norm1.T, norm2.T
)
xyz = (homogeneous[:3] / homogeneous[3]).T

C1 = np.zeros(3)
C2 = -R.T @ t

results = []

for i, point in enumerate(xyz):
    p1 = point
    p2 = R @ point + t

    depth1 = p1[2]
    depth2 = p2[2]

    ray1 = p1 - C1
    ray2 = p1 - C2

    cosine = np.dot(ray1, ray2) / (
        np.linalg.norm(ray1) * np.linalg.norm(ray2)
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))

    observed1 = np.array([*norm1[i], 1.0])
    observed2 = np.array([*norm2[i], 1.0])

    predicted1 = p1 / np.linalg.norm(p1)
    predicted2 = p2 / np.linalg.norm(p2)

    angular1 = np.degrees(np.arccos(np.clip(
        np.dot(observed1 / np.linalg.norm(observed1), predicted1),
        -1, 1
    )))
    angular2 = np.degrees(np.arccos(np.clip(
        np.dot(observed2 / np.linalg.norm(observed2), predicted2),
        -1, 1
    )))

    positive_depth = depth1 > 0 and depth2 > 0
    max_angular_error = max(angular1, angular2)

    results.append((
        i,
        int(matches[i, 0]),
        int(matches[i, 1]),
        angle,
        depth1,
        depth2,
        max_angular_error,
        positive_depth,
    ))

print("\nALL VERIFIED MATCHES")
print(
    "ROW  FEATURES       ANGLE     DEPTH1      DEPTH2"
    "      MAX_ANG_ERR  CHEIRALITY"
)
print("-" * 90)

for row in results:
    i, f1, f2, angle, d1, d2, err, positive = row
    print(
        f"{i:3d}  {f1:4d}->{f2:<4d}  "
        f"{angle:8.3f}  {d1:10.3f}  {d2:10.3f}  "
        f"{err:10.4f}  {positive}"
    )

angles = np.array([r[3] for r in results])
errors = np.array([r[6] for r in results])
positive = np.array([r[7] for r in results])

print("\nSUMMARY")
print("Verified matches:", len(results))
print("Positive depth in both cameras:", positive.sum())
print("Triangulation angle below 2 degrees:", (angles < 2).sum())
print("Triangulation angle >= 2 degrees:", (angles >= 2).sum())
print("Angular error above 5 degrees:", (errors > 5).sum())
print("Median triangulation angle:", np.median(angles))
print("Minimum triangulation angle:", np.min(angles))
print("Median maximum angular error:", np.median(errors))
print("Maximum angular error:", np.max(errors))

print("\nREJECTION CANDIDATES")
for row in results:
    i, f1, f2, angle, d1, d2, err, pos = row
    reasons = []
    if not pos:
        reasons.append("CHEIRALITY")
    if angle < 2:
        reasons.append("MIN_ANGLE")
    if err > 5:
        reasons.append("ANGULAR_ERROR")
    if reasons:
        print(f"{f1:4d}->{f2:<4d}: {', '.join(reasons)}")
