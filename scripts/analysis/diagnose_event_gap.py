from pathlib import Path
import h5py
import numpy as np

ROOT = Path("data/01_peanuts_light")
FRAME_ID = 1750
WINDOW_US = 5000
INSPECT_RADIUS_US = 300_000


def lower_bound(ds, value):
    lo, hi = 0, len(ds)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(ds[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


rgb_ts = np.loadtxt(ROOT / "images_timestamps.txt", dtype=np.int64)
timestamp = int(rgb_ts[FRAME_ID])

start_t = timestamp - WINDOW_US
end_t = timestamp + WINDOW_US

print("=" * 75)
print(f"FRAME {FRAME_ID}")
print("=" * 75)
print(f"RGB timestamp: {timestamp}")
print(f"Event window:  [{start_t}, {end_t})")
print(f"RGB interval before: {rgb_ts[FRAME_ID] - rgb_ts[FRAME_ID-1]} us")
print(f"RGB interval after:  {rgb_ts[FRAME_ID+1] - rgb_ts[FRAME_ID]} us")

print("\nNearby RGB timestamps:")
for i in range(FRAME_ID - 5, FRAME_ID + 6):
    print(f"  frame {i:4d}: {rgb_ts[i]}  "
          f"(offset from frame 1750: {(rgb_ts[i]-timestamp)/1000:+.3f} ms)")

with h5py.File(ROOT / "events.h5", "r") as f:
    t = f["t"]

    lo = lower_bound(t, start_t)
    hi = lower_bound(t, end_t)

    print("\nEvent stream:")
    print(f"  Total events: {len(t):,}")
    print(f"  First timestamp: {int(t[0])}")
    print(f"  Last timestamp:  {int(t[-1])}")
    print(f"  Window indices:  [{lo}, {hi})")
    print(f"  Events in window: {hi-lo:,}")

    if hi > lo:
        print(f"  First event in window: {int(t[lo])}")
        print(f"  Last event in window:  {int(t[hi-1])}")
    else:
        print("  Window is genuinely empty according to the stored timestamps.")

    inspect_start = timestamp - INSPECT_RADIUS_US
    inspect_end = timestamp + INSPECT_RADIUS_US

    a = lower_bound(t, inspect_start)
    b = lower_bound(t, inspect_end)

    # Include one event immediately before and after the inspected interval.
    a = max(0, a - 1)
    b = min(len(t), b + 1)

    local_t = np.asarray(t[a:b], dtype=np.int64)

    print("\nLargest consecutive-event gaps within +/-300 ms:")
    if len(local_t) >= 2:
        diffs = np.diff(local_t)
        largest = np.argsort(diffs)[-10:][::-1]

        for j in largest:
            left = int(local_t[j])
            right = int(local_t[j + 1])
            print(
                f"  gap={int(diffs[j]):>9,} us "
                f"({diffs[j]/1000:>9.3f} ms) | "
                f"{left} -> {right} | "
                f"relative to RGB: "
                f"{(left-timestamp)/1000:+.3f} to "
                f"{(right-timestamp)/1000:+.3f} ms"
            )

    print("\nEvents in successive 10 ms bins around frame 1750:")
    bin_start = timestamp - 150_000
    bin_end = timestamp + 150_000

    for left in range(bin_start, bin_end, 10_000):
        right = left + 10_000
        i = lower_bound(t, left)
        j = lower_bound(t, right)
        print(
            f"  {((left-timestamp)/1000):+8.1f} to "
            f"{((right-timestamp)/1000):+8.1f} ms: "
            f"{j-i:>9,} events"
        )

print("\nDone.")
