exec(open("test_fresh_three_view_geometry.py").read().split(
    'print("\\n===== THREE-VIEW TRIANGULATION =====")'
)[0])

# Camera centres in frame-1670 coordinates.
C1 = np.zeros(3)
C2 = -R21.T @ t21
C3 = -R31.T @ t31

def ray_angle(X, C_a, C_b):
    va = X - C_a
    vb = X - C_b
    va /= np.linalg.norm(va, axis=1, keepdims=True)
    vb /= np.linalg.norm(vb, axis=1, keepdims=True)
    return np.degrees(np.arccos(
        np.clip(np.sum(va * vb, axis=1), -1, 1)
    ))

angles12 = ray_angle(X, C1, C2)
angles13 = ray_angle(X, C1, C3)
angles23 = ray_angle(X, C2, C3)
minimum = np.minimum.reduce([angles12, angles13, angles23])

valid = positive

print("Positive-depth points:", int(valid.sum()))
for label, values in [
    ("1670-1675", angles12),
    ("1670-1680", angles13),
    ("1675-1680", angles23),
    ("Minimum pairwise angle", minimum),
]:
    v = values[valid]
    print(
        f"{label}: median={np.median(v):.3f}°, "
        f"P10={np.percentile(v,10):.3f}°, "
        f"min={np.min(v):.3f}°"
    )

for threshold in [0.5, 1.0, 1.5, 2.0, 4.0, 6.0]:
    print(
        f"Points with minimum angle >= {threshold}°:",
        int(np.sum(valid & (minimum >= threshold)))
    )

conn.close()
