"""Measure lighting, motion, event-rate and ground-truth profiles of the EDS sequences.

Reads the official rosbags with HTTP range requests: the bag index, all IMU and
pose messages, and sampled frame pairs. Nothing but the output CSV is written to
disk. All 16 sequences transfer roughly 1 GB.

    python scripts/analysis/profile_eds_sequences.py [SEQUENCE ...] [--out FILE.csv]

Results and label definitions: docs/EDS_SEQUENCE_PROFILES.md
"""

import argparse
import bz2
import csv
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

BASE_URL = "https://download.ifi.uzh.ch/rpg/eds/dataset"
SEQUENCES = {
    "00_peanuts_dark": "vrpn",
    "01_peanuts_light": "vrpn",
    "02_rocket_earth_light": "vrpn",
    "03_rocket_earth_dark": "vrpn",
    "04_floor_loop": "vrpn",
    "05_rpg_building": "vrpn",
    "06_ziggy_and_fuzz": "vrpn",
    "07_ziggy_and_fuzz_hdr": "vrpn",
    "08_peanuts_running": "vrpn",
    "09_ziggy_flying_pieces": "vrpn",
    "10_office": "vrpn",
    "11_all_characters": "vrpn",
    "12_floor_eight_loop": "vrpn",
    "13_airplane": "vicon",
    "14_ziggy_in_the_arena": "vicon",
    "15_apartment_day": "apriltags",
}
TOPICS = {
    "sensor_msgs/Image": "image",
    "dvs_msgs/EventArray": "events",
    "sensor_msgs/Imu": "imu",
    "geometry_msgs/PoseStamped": "pose",
}
FAST_DPS = 100.0  # a 1 s window is fast if its median rotation rate exceeds this
DARK_LEVEL = 16  # grey values below this count as nearly black
EVENT_BYTES = 13  # serialized dvs_msgs/Event
EVENT_ARRAY_OVERHEAD = 95  # record header, index entry and message header


# --- Minimal ROS1 bag reader over HTTP ---------------------------------------


def fetch(url, start, end=None):
    byte_range = f"bytes={start}-{'' if end is None else end - 1}"
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"Range": byte_range})
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise OSError(f"range request not honoured: {response.status}")
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2)


def uint(raw):
    return int.from_bytes(raw, "little")


def bag_time(raw):
    sec, nsec = struct.unpack("<II", raw)
    return sec + nsec * 1e-9


def parse_header(raw):
    fields, pos = {}, 0
    while pos < len(raw):
        size = uint(raw[pos : pos + 4])
        key, value = raw[pos + 4 : pos + 4 + size].split(b"=", 1)
        fields[key.decode()] = value
        pos += 4 + size
    return fields


def records(raw):
    pos = 0
    while pos + 4 <= len(raw):
        size = uint(raw[pos : pos + 4])
        header = parse_header(raw[pos + 4 : pos + 4 + size])
        pos += 4 + size
        size = uint(raw[pos : pos + 4])
        yield header, raw[pos + 4 : pos + 4 + size]
        pos += 4 + size


def read_index(url):
    """Return {topic kind: connection id} and chunks (start, end, time, counts)."""
    bag_header = next(records(fetch(url, 0, 4109)[13:]))[0]  # skip "#ROSBAG V2.0\n"
    index_pos = uint(bag_header["index_pos"])
    connections, infos = {}, []
    for header, data in records(fetch(url, index_pos)):
        if header["op"] == b"\x07":
            kind = TOPICS[parse_header(data)["type"].decode()]
            connections[kind] = uint(header["conn"])
        elif header["op"] == b"\x06":
            counts = dict(struct.iter_unpack("<II", data))
            infos.append((uint(header["chunk_pos"]), bag_time(header["start_time"]), counts))
    infos.sort(key=lambda info: info[0])
    ends = [info[0] for info in infos[1:]] + [index_pos]
    return connections, [(p, e, t, c) for (p, t, c), e in zip(infos, ends)]


def read_chunk(url, start, end):
    header, data = next(records(fetch(url, start, end)))
    if header["compression"] == b"bz2":
        data = bz2.decompress(data)
    elif header["compression"] != b"none":
        raise ValueError(f"unsupported compression {header['compression']}")
    return [(uint(h["conn"]), m) for h, m in records(data) if h["op"] == b"\x02"]


def stamp_and_body(message):
    sec, nsec = struct.unpack_from("<II", message, 4)
    return sec + nsec * 1e-9, message[16 + uint(message[12:16]) :]


def decode_gray(body):
    height, width = struct.unpack_from("<II", body)
    size = uint(body[8:12])
    encoding = body[12 : 12 + size].decode()
    if encoding != "rgb8":
        raise ValueError(f"unexpected image encoding {encoding}")
    pos = 12 + size + 1 + 4 + 4  # is_bigendian, step (wrong in EDS), data length
    pixels = np.frombuffer(body, np.uint8, height * width * 3, pos)
    return cv2.cvtColor(pixels.reshape(height, width, 3), cv2.COLOR_RGB2GRAY)


# --- Metrics ------------------------------------------------------------------


def fast_windows(times, rates):
    """Merge fast 1 s windows that are at most 2 s apart."""
    windows = []
    for second in range(int(times[-1])):
        inside = (times >= second) & (times < second + 1)
        if not inside.any() or np.median(rates[inside]) <= FAST_DPS:
            continue
        if windows and second - windows[-1][1] <= 2:
            windows[-1][1] = second + 1
        else:
            windows.append([second, second + 1])
    return " ".join(f"{a}-{b}" for a, b in windows)


def linear_speeds(times, positions):
    """Speeds over about 0.1 s, skipping ground-truth gaps."""
    later = np.searchsorted(times, times + 0.1)
    valid = later < len(times)
    first, second = np.flatnonzero(valid), later[valid]
    dt = times[second] - times[first]
    keep = (dt > 0.09) & (dt < 0.2)
    distance = np.linalg.norm(positions[second] - positions[first], axis=1)
    return distance[keep] / dt[keep]


def count_events(chunks, connections, sizes):
    """Estimate the event count from chunk sizes (bags are uncompressed)."""
    total = 0
    event_id = connections["events"]
    for start, end, _, counts in chunks:
        arrays = counts.get(event_id, 0)
        if not arrays:
            continue
        other = sum(n * (58 + sizes[c]) for c, n in counts.items() if c != event_id)
        payload = end - start - 200 - 70 * len(counts) - other
        total += (payload - arrays * EVENT_ARRAY_OVERHEAD) / EVENT_BYTES
    return total


def image_metrics(pairs):
    mask = np.zeros(pairs[0][0][1].shape, np.uint8)
    mask[10:460] = 255  # skip the black undistortion border
    sift = cv2.SIFT_create(contrastThreshold=0.03)
    rows, flows = [], []
    lk = dict(winSize=(21, 21), maxLevel=4)
    for (t1, g1), (t2, g2) in pairs:
        values = g1[mask > 0]
        rows.append(
            (np.median(values), (values < DARK_LEVEL).mean(), len(sift.detect(g1, mask)))
        )
        corners = cv2.goodFeaturesToTrack(g1, 300, 0.01, 8, mask=mask)
        if corners is None or t2 - t1 > 0.06:
            continue
        moved, ok1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, corners, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, moved, None, **lk)
        good = (ok1 & ok2).ravel().astype(bool)
        good &= np.linalg.norm(corners - back, axis=2).ravel() < 1
        if good.sum() > 8:
            shift = np.linalg.norm(moved - corners, axis=2).ravel()[good]
            flows.append(np.median(shift) / (t2 - t1))
    median, dark, features = np.median(rows, axis=0)
    return {
        "brightness_median": round(median, 1),
        "dark_pixel_fraction": round(dark, 2),
        "sift_keypoints": int(features),
        "flow_median_px_s": round(np.median(flows)) if flows else "",
    }


def profile(name, samples):
    url = f"{BASE_URL}/{name}/dual_setup_with_{SEQUENCES[name]}.0.bag"
    connections, chunks = read_index(url)
    kinds = {conn: kind for kind, conn in connections.items()}

    image_chunks = [c for c in chunks if connections["image"] in c[3]]
    n = len(image_chunks)
    picks = np.linspace(n * 0.01, n * 0.99 - 2, samples).astype(int)
    wanted = {image_chunks[i][:2] for p in picks for i in (p, p + 1)}
    for chunk in chunks:
        if connections["imu"] in chunk[3] or connections["pose"] in chunk[3]:
            wanted.add(chunk[:2])

    imu, poses, frames, sizes = [], [], [], {}
    with ThreadPoolExecutor(8) as pool:
        for messages in pool.map(lambda c: read_chunk(url, *c), sorted(wanted)):
            for conn, message in messages:
                kind = kinds[conn]
                if kind == "events":
                    continue
                sizes[conn] = len(message)
                stamp, body = stamp_and_body(message)
                if kind == "imu":  # quaternion and covariance precede the rates
                    imu.append((stamp, *struct.unpack_from("<3d", body, 104)))
                elif kind == "pose":
                    poses.append((stamp, *struct.unpack_from("<3d", body)))
                else:
                    frames.append((stamp, decode_gray(body)))
    imu, poses = np.array(sorted(imu)), np.array(sorted(poses))
    frames.sort(key=lambda frame: frame[0])
    pairs = [(a, b) for a, b in zip(frames, frames[1:]) if b[0] - a[0] < 0.06]

    origin = image_chunks[0][2]
    duration = image_chunks[-1][2] - origin
    frame_count = sum(c[3][connections["image"]] for c in image_chunks)
    rates = np.degrees(np.linalg.norm(imu[:, 1:4], axis=1))
    speeds = linear_speeds(poses[:, 0], poses[:, 1:4])
    half_seconds = np.unique(np.floor((poses[:, 0] - origin) * 2)).size
    events = count_events(chunks, connections, sizes)
    return {
        "sequence": name,
        "duration_s": round(duration, 1),
        "fps": round(frame_count / duration, 1),
        **image_metrics(pairs),
        "gyro_median_dps": round(np.median(rates), 1),
        "gyro_p95_dps": round(np.percentile(rates, 95), 1),
        "fast_windows_s": fast_windows(imu[:, 0] - origin, rates),
        "speed_median_mps": round(np.median(speeds), 2),
        "speed_p95_mps": round(np.percentile(speeds, 95), 2),
        "events_M": round(events / 1e6, 1),
        "event_rate_M_s": round(events / duration / 1e6, 1),
        "gt_coverage": round(min(1.0, half_seconds / 2 / duration), 2),
        "gt_max_gap_s": round(np.diff(poses[:, 0]).max(), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sequences", nargs="*", help="default: all 16")
    parser.add_argument("--samples", type=int, default=30, help="frame pairs per sequence")
    parser.add_argument("--out", help="CSV output path")
    args = parser.parse_args()
    unknown = set(args.sequences) - set(SEQUENCES)
    if unknown:
        parser.error(f"unknown sequences: {', '.join(sorted(unknown))}")

    results = []
    for name in args.sequences or SEQUENCES:
        result = profile(name, args.samples)
        results.append(result)
        print(" ".join(f"{k}={v}" for k, v in result.items()), flush=True)
    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
