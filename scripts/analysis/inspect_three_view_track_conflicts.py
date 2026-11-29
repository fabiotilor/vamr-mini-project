exec(open("test_fresh_three_view_geometry.py").read().split(
    'print("\\n===== THREE-VIEW TRIANGULATION =====")'
)[0])

m02 = get_matches(1670, 1680)

chain = {
    (int(a), int(c))
    for a, _, c in tracks
}
direct = set(map(tuple, m02.tolist()))

chain0 = {a for a, c in chain}
chain2 = {c for a, c in chain}
direct0 = {a for a, c in direct}
direct2 = {c for a, c in direct}

print("Sequential tracks:", len(chain))
print("Direct 1670-1680 matches:", len(direct))
print("Shared exact endpoint pairs:", len(chain & direct))
print("Shared frame-1670 feature indices:",
      len(chain0 & direct0))
print("Shared frame-1680 feature indices:",
      len(chain2 & direct2))

# How many direct matches contradict a chained correspondence?
chain_map = {a: c for a, c in chain}
conflicts = [
    (a, c, chain_map[a])
    for a, c in direct
    if a in chain_map and chain_map[a] != c
]

print("Direct matches conflicting with a chained track:", len(conflicts))
print("Examples:", conflicts[:10])

conn.close()
