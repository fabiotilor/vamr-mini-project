#!/usr/bin/env python3
"""Pack the small run4 files that the notebook (WP3 + result tables) needs into one archive.

Run on the machine that holds the canonical run4 root, e.g.

    python scripts/analysis/export_run4_wp3_inputs.py \
        --run-root /media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run4 \
        --output run4_wp3_inputs.tar.gz

Copy the archive to MyDrive/vamr/ (Colab) or data/ (Mac); notebook/vamr_setup.ipynb
unpacks it into data/run4/. The run4 root is only read.

Included per sequence (runs/<seq>/hybrid_auto_v1 and supplementary_queries_v1/<seq>):
JSON/CSV/Markdown metadata and evaluation files, map/reconstruction/*.bin,
map/map_netvlad.h5, map/*.txt and localization/<method>/localization_results.txt.
Excluded: COLMAP database, SuperPoint/LightGlue feature and match files, rendered
event representations and per-query localization folders.
"""
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

METADATA_SUFFIXES = {".json", ".csv", ".md"}
MAX_METADATA_BYTES = 50 * 1024**2


def wanted(rel: Path, size: int) -> bool:
    parts = rel.parts
    if any(p.startswith("query_") for p in parts[:-1]) or "representations" in parts and rel.suffix not in METADATA_SUFFIXES:
        return False
    if "map" in parts:
        if "reconstruction" in parts:
            return rel.suffix == ".bin"
        if rel.name == "map_netvlad.h5" or rel.suffix in {".txt"} | METADATA_SUFFIXES:
            return True
        return False
    if rel.name == "localization_results.txt" and "localization" in parts:
        return True
    return rel.suffix in METADATA_SUFFIXES and size <= MAX_METADATA_BYTES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", type=Path, required=True, help="canonical run4 root")
    ap.add_argument("--output", type=Path, required=True, help="archive to write (.tar.gz)")
    ap.add_argument("--sequences", nargs="*", help="only these sequences (default: all)")
    args = ap.parse_args()
    root = args.run_root.resolve()
    if not (root / "runs").is_dir():
        raise SystemExit(f"{root} has no runs/ directory")
    if root in args.output.resolve().parents:
        raise SystemExit("Refusing to write the archive inside the run4 root")

    sources = [root / "orchestrator"]
    for top in ("runs", "supplementary_queries_v1"):
        for seq_dir in sorted((root / top).glob("*")):
            if seq_dir.is_dir() and (not args.sequences or seq_dir.name in args.sequences):
                sources.append(seq_dir)

    files, total = [], 0
    for src in sources:
        for path in sorted(src.rglob("*")) if src.is_dir() else []:
            if path.is_file() and not path.is_symlink():
                rel = path.relative_to(root)
                size = path.stat().st_size
                if rel.parts[0] == "orchestrator" and rel.suffix not in METADATA_SUFFIXES:
                    continue
                if wanted(rel, size):
                    files.append(rel); total += size
    for seq_dir in sorted((root / "runs").glob("*/hybrid_auto_v1")):
        for need in ("map/reconstruction/points3D.bin", "map/map_netvlad.h5", "prepared_sequence.json"):
            if (not args.sequences or seq_dir.parent.name in args.sequences) and Path(need) not in {
                    f.relative_to(seq_dir.relative_to(root)) for f in files if seq_dir.relative_to(root) in f.parents}:
                print(f"warning: {seq_dir.parent.name} has no {need}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w:gz") as tar:
        for rel in files:
            tar.add(root / rel, arcname=str(rel))
    print(f"{len(files)} files, {total / 1024**2:.1f} MiB uncompressed -> {args.output}")


if __name__ == "__main__":
    main()
