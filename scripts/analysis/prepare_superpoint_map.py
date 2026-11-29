import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "hloc"))

from hloc import pairs_from_retrieval

ROOT = Path("data/01_peanuts_light")
HLOC = ROOT / "hloc"

descriptors = HLOC / "map_netvlad.h5"
pairs = HLOC / "map_pairs_netvlad.txt"

pairs_from_retrieval.main(
    descriptors=descriptors,
    output=pairs,
    num_matched=20,
)

lines = pairs.read_text().splitlines()

print("\nGenerated reference pairs:", len(lines))
print("Unique images:", len({
    name
    for line in lines
    for name in line.split()
}))
print("\nFirst 10 pairs:")
for line in lines[:10]:
    print(line)
