#!/usr/bin/env python3

from pathlib import Path
import h5py
import numpy as np

ROOT = Path("data/01_peanuts_light")
EVENTS = ROOT / "events.h5"


def show_attrs(obj, indent=""):
    for key, value in obj.attrs.items():
        print(f"{indent}{key}: {value}")


print("=" * 80)
print("EVENT HDF5 STRUCTURE")
print("=" * 80)

with h5py.File(EVENTS, "r") as f:
    print("Root attributes:")
    show_attrs(f, "  ")

    def inspect(name, obj):
        print(f"\n/{name}")
        show_attrs(obj, "  ")

        if isinstance(obj, h5py.Group):
            print("  Type: group")
            return

        print("  Shape:", obj.shape)
        print("  Dtype:", obj.dtype)
        print("  Compression:", obj.compression)
        print("  Chunks:", obj.chunks)

        if obj.size == 0:
            return

        try:
            if obj.ndim == 0:
                print("  Value:", obj[()])
            else:
                n = min(5, obj.shape[0])
                print(f"  First {n} entries:")
                print(obj[:n])

                if obj.shape[0] > n:
                    print(f"  Last {n} entries:")
                    print(obj[-n:])
        except Exception as e:
            print("  Sample read failed:", repr(e))

    f.visititems(inspect)


def inspect_text_file(path, n=8):
    print("\n" + "=" * 80)
    print(path)
    print("=" * 80)

    with path.open() as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            print(line.rstrip())


inspect_text_file(ROOT / "images_timestamps.txt")
inspect_text_file(ROOT / "images" / "timestamps.txt")
inspect_text_file(ROOT / "stamped_groundtruth.txt")
inspect_text_file(ROOT / "imu.csv")

print("\n" + "=" * 80)
print("FILE COUNTS")
print("=" * 80)

for name in [
    "images_timestamps.txt",
    "images/timestamps.txt",
    "stamped_groundtruth.txt",
    "imu.csv",
]:
    path = ROOT / name
    if path.exists():
        with path.open() as f:
            print(f"{name}: {sum(1 for _ in f)} lines")
