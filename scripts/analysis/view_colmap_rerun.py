import argparse
from pathlib import Path

import numpy as np
import rerun as rr


DEFAULT_PLY = (
    "data/01_peanuts_light/reconstruction/calibrated/points_filtered.ply"
)


def load_ply(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"PLY file not found: {path}")

    with path.open("r") as f:
        header_lines = 0
        vertex_count = None
        properties = []
        in_vertex = False

        while True:
            line = f.readline()
            if not line:
                raise ValueError("Unexpected end of PLY header")

            header_lines += 1
            line = line.strip()

            if line.startswith("element vertex"):
                vertex_count = int(line.split()[2])
                in_vertex = True
            elif line.startswith("element "):
                in_vertex = False
            elif line.startswith("property ") and in_vertex:
                properties.append(line.split()[-1])
            elif line == "end_header":
                break

    if vertex_count is None:
        raise ValueError("PLY header does not contain a vertex count")

    required = ["x", "y", "z", "red", "green", "blue"]
    if not all(name in properties for name in required):
        raise ValueError(f"Expected XYZ and RGB properties, got: {properties}")

    data = np.loadtxt(path, skiprows=header_lines)

    if vertex_count == 0:
        raise ValueError("PLY contains no points")

    data = np.atleast_2d(data)

    positions = data[:, [properties.index(c) for c in ["x", "y", "z"]]]
    colors = data[:, [properties.index(c) for c in ["red", "green", "blue"]]]
    colors = np.clip(colors, 0, 255).astype(np.uint8)

    return positions, colors


def main():
    parser = argparse.ArgumentParser(
        description="Visualize a COLMAP PLY point cloud in Rerun."
    )
    parser.add_argument(
        "ply",
        nargs="?",
        default=DEFAULT_PLY,
        help="Path to a colored ASCII PLY file",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=0.01,
        help="Point radius in reconstruction units (default: 0.01)",
    )
    args = parser.parse_args()

    positions, colors = load_ply(args.ply)

    print(f"Loaded: {args.ply}")
    print(f"Points: {len(positions):,}")
    print(f"Coordinate bounds:")
    print(f"  X: {positions[:, 0].min():.3f} to {positions[:, 0].max():.3f}")
    print(f"  Y: {positions[:, 1].min():.3f} to {positions[:, 1].max():.3f}")
    print(f"  Z: {positions[:, 2].min():.3f} to {positions[:, 2].max():.3f}")

    rr.init("COLMAP EDS Peanuts Light", spawn=True)

    rr.log(
        "world/points",
        rr.Points3D(
            positions=positions,
            colors=colors,
            radii=args.radius,
        ),
    )

    print("\nPoint cloud sent to Rerun Viewer.")
    print("Close the Viewer window to end the session.")


if __name__ == "__main__":
    main()
