exec(open("inspect_late_pair_keypoints.py").read().split(
    'print("DUPLICATE / NEAR-DUPLICATE KEYPOINTS")'
)[0])

def coord_key(p):
    return tuple(np.round(p, 5))

coordinate_pairs = {}
source_to_targets = {}
target_to_sources = {}

for a, b in matches:
    a, b = int(a), int(b)
    ka, kb = coord_key(xy1[a]), coord_key(xy2[b])

    coordinate_pairs.setdefault((ka, kb), []).append((a, b))
    source_to_targets.setdefault(ka, set()).add(kb)
    target_to_sources.setdefault(kb, set()).add(ka)

print("MATCH COUNTS")
print("Raw verified matches:", len(matches))
print("Unique source coordinates:", len(source_to_targets))
print("Unique target coordinates:", len(target_to_sources))
print("Unique coordinate pairs:", len(coordinate_pairs))

print("\nDUPLICATE COORDINATE PAIRS")
for (ka, kb), pairs in coordinate_pairs.items():
    if len(pairs) > 1:
        print(f"{pairs}: {ka} -> {kb}")

print("\nSOURCE COORDINATES MAPPING TO MULTIPLE TARGETS")
for ka, targets in source_to_targets.items():
    if len(targets) > 1:
        print(ka, "->", targets)

print("\nTARGET COORDINATES MAPPING FROM MULTIPLE SOURCES")
for kb, sources in target_to_sources.items():
    if len(sources) > 1:
        print(kb, "<-", sources)

conn.close()
