from pathlib import Path

import cv2
import numpy as np
import pandas as pd

QUERY = "frame_0000001527.png"

IMAGE = Path("data/01_peanuts_light/queries/images") / QUERY
CSV = Path("data/01_peanuts_light/hloc/frame_1527_reprojection_residuals.csv")
OUT = Path("data/01_peanuts_light/hloc/visualizations")
OUT.mkdir(parents=True, exist_ok=True)


def add_label(image, text, y=30):
    cv2.putText(
        image, text, (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        image, text, (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 0, 0), 1, cv2.LINE_AA
    )


def point(x, y):
    return (int(round(x)), int(round(y)))


image = cv2.imread(str(IMAGE))
if image is None:
    raise FileNotFoundError(f"Could not read query image: {IMAGE}")

df = pd.read_csv(CSV)
df = df[df["pnp_inlier"] == True].copy()

print(f"Query image: {IMAGE}")
print(f"Image dimensions: {image.shape[1]} x {image.shape[0]}")
print(f"PnP inliers: {len(df)}")

# ---------------------------------------------------------
# 1. Combined overlay
# ---------------------------------------------------------

overlay = image.copy()

for _, r in df.iterrows():
    observed = point(r.query_x, r.query_y)
    pnp = point(r.pnp_projected_x, r.pnp_projected_y)
    gt = point(r.gt_projected_x, r.gt_projected_y)

    # Observed feature location.
    cv2.circle(overlay, observed, 3, (0, 255, 0), -1)

    # PnP projection.
    cv2.circle(overlay, pnp, 3, (255, 150, 0), -1)
    cv2.line(overlay, observed, pnp, (255, 150, 0), 1)

    # GT projection.
    cv2.circle(overlay, gt, 3, (0, 0, 255), -1)
    cv2.arrowedLine(
        overlay, observed, gt,
        (0, 0, 255), 1, cv2.LINE_AA, tipLength=0.2
    )

add_label(overlay, "Observed: GREEN | PnP: BLUE | GT: RED")
cv2.imwrite(str(OUT / "frame_1527_overlay.png"), overlay)

# ---------------------------------------------------------
# 2. PnP residual vectors
# ---------------------------------------------------------

pnp_image = image.copy()

for _, r in df.iterrows():
    observed = point(r.query_x, r.query_y)
    projected = point(r.pnp_projected_x, r.pnp_projected_y)

    cv2.circle(pnp_image, observed, 3, (0, 255, 0), -1)
    cv2.arrowedLine(
        pnp_image, observed, projected,
        (255, 150, 0), 1, cv2.LINE_AA, tipLength=0.3
    )

add_label(pnp_image, "PnP residuals: observed -> PnP projection")
cv2.imwrite(str(OUT / "frame_1527_pnp_residuals.png"), pnp_image)

# ---------------------------------------------------------
# 3. GT residual vectors
# ---------------------------------------------------------

gt_image = image.copy()

for _, r in df.iterrows():
    observed = point(r.query_x, r.query_y)
    projected = point(r.gt_projected_x, r.gt_projected_y)

    cv2.circle(gt_image, observed, 3, (0, 255, 0), -1)
    cv2.arrowedLine(
        gt_image, observed, projected,
        (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.2
    )

add_label(gt_image, "GT residuals: observed -> GT projection")
cv2.imwrite(str(OUT / "frame_1527_gt_residuals.png"), gt_image)

# ---------------------------------------------------------
# 4. Side-by-side comparison
# ---------------------------------------------------------

comparison = np.concatenate(
    [pnp_image, gt_image],
    axis=1
)

cv2.imwrite(str(OUT / "frame_1527_residual_comparison.png"), comparison)

print("\nSaved visualizations:")
for path in sorted(OUT.glob("frame_1527_*.png")):
    print(f"  {path}")
