import numpy as np
import pycolmap

PATH = (
    "data/01_peanuts_light/reconstruction/"
    "late_pair_fixed_camera/output/0"
)

rec = pycolmap.Reconstruction(PATH)

print("CAMERA")
for camera in rec.cameras.values():
    print("Model:", camera.model_name)
    print("Parameters:", camera.params)

print("\nREGISTERED IMAGES")
for image in rec.images.values():
    print(
        image.name,
        "observations:", image.num_points3D
    )

print("\n3D POINTS")

errors = []
angles = []
positions = []
track_lengths = []

for point_id, point in rec.points3D.items():
    xyz = np.asarray(point.xyz)
    errors.append(point.error)
    positions.append(xyz)

    observations = list(point.track.elements)
    track_lengths.append(len(observations))

    camera_centres = []

    for obs in observations:
        image = rec.images[obs.image_id]
        camera_centres.append(
            image.cam_from_world().inverse().translation
        )

    if len(camera_centres) >= 2:
        direction1 = xyz - camera_centres[0]
        direction2 = xyz - camera_centres[1]

        direction1 /= np.linalg.norm(direction1)
        direction2 /= np.linalg.norm(direction2)

        angle = np.degrees(np.arccos(np.clip(
            np.dot(direction1, direction2), -1, 1
        )))
        angles.append(angle)
    else:
        angle = float("nan")

    print(
        f"Point {point_id}: "
        f"error={point.error:.3f}px, "
        f"angle={angle:.3f}deg, "
        f"track={len(observations)}, "
        f"xyz={xyz}"
    )

print("\nSUMMARY")
print("Registered images:", rec.num_reg_images())
print("3D points:", len(errors))
print("Median reprojection error:", np.median(errors))
print("P90 reprojection error:", np.percentile(errors, 90))
print("Maximum reprojection error:", np.max(errors))
print("Median triangulation angle:", np.median(angles))
print("P10 triangulation angle:", np.percentile(angles, 10))
print("Track length distribution:", {
    n: track_lengths.count(n)
    for n in sorted(set(track_lengths))
})

positions = np.asarray(positions)
print("3D bounding-box extent:", np.ptp(positions, axis=0))
