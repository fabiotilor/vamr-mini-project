#!/usr/bin/env python3
"""Deterministic temporal plus NetVLAD pair generation for a selected image set."""
from __future__ import annotations

import json
from pathlib import Path
import time
from collections.abc import Sequence

import h5py
import numpy as np
import torch

from hloc import extract_features, pairs_from_retrieval


def validate_netvlad_file(path: Path, image_names: Sequence[str]) -> dict:
    """Read-only validation for a reusable complete NetVLAD artifact."""
    expected = set(image_names)
    if len(expected) != len(image_names):
        raise ValueError("NetVLAD validation image list contains duplicates")
    with h5py.File(path, "r") as descriptors:
        existing = set(descriptors.keys())
        if existing != expected:
            raise RuntimeError("NetVLAD descriptor groups do not exactly cover selected references "
                               f"(missing={sorted(expected - existing)[:5]}, extra={sorted(existing - expected)[:5]})")
        for name in image_names:
            if "global_descriptor" not in descriptors[name]:
                raise RuntimeError(f"NetVLAD descriptor group is missing global_descriptor: {name}")
            descriptor = descriptors[name]["global_descriptor"]
            if (descriptor.shape != (4096,) or not np.issubdtype(descriptor.dtype, np.number)
                    or not np.isfinite(descriptor[:]).all()):
                raise RuntimeError(f"NetVLAD descriptor has invalid shape or values for {name}: "
                                   f"shape={descriptor.shape}, dtype={descriptor.dtype}")
    return {"path": str(path.resolve()), "image_count": len(expected), "descriptor_dimension": 4096}


def normalize_additional_pairs(additional_pairs: Sequence[Sequence[str]] | None
                               ) -> list[tuple[str, str]]:
    """Validate the explicit list-of-two-filenames representation."""
    if additional_pairs is None:
        return []
    if isinstance(additional_pairs, (str, bytes)) or not isinstance(additional_pairs, Sequence):
        raise ValueError(f"additional_pairs must be a sequence of two-filename pairs; got {additional_pairs!r}")
    normalized = []
    seen = set()
    for index, pair in enumerate(additional_pairs):
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence):
            raise ValueError(f"additional_pairs[{index}] must be a pair containing exactly two filenames; got {pair!r}")
        if len(pair) != 2:
            raise ValueError(f"additional_pairs[{index}] must contain exactly two filenames; got {pair!r}")
        if any(not isinstance(name, str) or not name.strip() for name in pair):
            raise ValueError(f"additional_pairs[{index}] must contain two nonempty string filenames; got {pair!r}")
        first, second = pair
        if first == second:
            raise ValueError(f"additional_pairs[{index}] must name two distinct images; got {pair!r}")
        duplicate_key = frozenset((first, second))
        if duplicate_key in seen:
            raise ValueError(f"additional_pairs[{index}] duplicates an earlier pair, possibly reversed: {pair!r}")
        seen.add(duplicate_key)
        normalized.append((first, second))
    return normalized


def compose_pairs(image_names: list[str], temporal_neighbors: int,
                  retrieval_directed: list[tuple[str, str]],
                  additional_pairs: Sequence[Sequence[str]] | None = None
                  ) -> tuple[list[tuple[str, str]], dict[str, int]]:
    if temporal_neighbors < 0:
        raise ValueError("temporal_neighbors must be nonnegative")
    if len(image_names) != len(set(image_names)):
        raise ValueError("Selected image list contains duplicates")
    validated_additional_pairs = normalize_additional_pairs(additional_pairs)
    selected = set(image_names)
    order = {name: index for index, name in enumerate(image_names)}
    temporal: set[tuple[str, str]] = set()
    for i, name in enumerate(image_names):
        for j in range(max(0, i - temporal_neighbors), min(len(image_names), i + temporal_neighbors + 1)):
            if i != j:
                temporal.add((image_names[min(i, j)], image_names[max(i, j)]))
    retrieval: set[tuple[str, str]] = set()
    for a, b in retrieval_directed:
        if a == b:
            continue
        if a not in selected or b not in selected:
            raise ValueError(f"Retrieval produced image outside selected reference set: {a}, {b}")
        retrieval.add((a, b) if order[a] < order[b] else (b, a))
    overlap = temporal & retrieval
    forced: set[tuple[str, str]] = set()
    for pair_index, (a, b) in enumerate(validated_additional_pairs):
        if a == b or a not in selected or b not in selected:
            raise ValueError(f"additional_pairs[{pair_index}]=({a!r}, {b!r}) is self-referential or outside "
                             "selected references")
        forced.add((a, b) if order[a] < order[b] else (b, a))
    ordered = sorted(temporal | retrieval | forced, key=lambda pair: (order[pair[0]], order[pair[1]]))
    return ordered, {"temporal_pairs": len(temporal), "retrieval_pairs": len(retrieval),
                     "overlapping_pairs": len(overlap), "forced_pairs": len(forced),
                     "forced_pairs_overlapping_existing_sources": len(forced & (temporal | retrieval))}


def generate_pairs(image_names: list[str], temporal_neighbors: int,
                   retrieval_top_k: int, image_dir: Path, output_dir: Path,
                   global_features: Path | None = None,
                   additional_pairs: Sequence[Sequence[str]] | None = None) -> dict:
    if temporal_neighbors < 0 or retrieval_top_k < 0:
        raise ValueError("temporal_neighbors and retrieval_top_k must be nonnegative")
    if len(image_names) != len(set(image_names)):
        raise ValueError("Selected image list contains duplicates")
    additional_pairs = normalize_additional_pairs(additional_pairs)
    selected = set(image_names)
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptor_path = global_features or output_dir / "map_netvlad.h5"
    descriptor_seconds = 0.0
    needs_extraction = not descriptor_path.is_file()
    if descriptor_path.is_file():
        try:
            with h5py.File(descriptor_path, "r") as descriptors:
                existing_names = set(descriptors.keys())
                if not existing_names <= selected:
                    raise RuntimeError("Existing NetVLAD file contains images outside the selected reference set")
                malformed = any("global_descriptor" not in descriptors[name] for name in existing_names)
                if not malformed:
                    for name in existing_names:
                        descriptor = descriptors[name]["global_descriptor"]
                        if (descriptor.shape != (4096,) or not np.issubdtype(descriptor.dtype, np.number)
                                or not np.isfinite(descriptor[:]).all()):
                            malformed = True
                            break
            if malformed:
                raise OSError("NetVLAD file contains an incomplete descriptor group")
            needs_extraction = existing_names != selected
        except OSError:
            stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
            archive = descriptor_path.with_name(f"{descriptor_path.stem}_incomplete_{stamp}{descriptor_path.suffix}")
            suffix = 1
            while archive.exists():
                archive = descriptor_path.with_name(
                    f"{descriptor_path.stem}_incomplete_{stamp}_{suffix}{descriptor_path.suffix}")
                suffix += 1
            descriptor_path.rename(archive)
            needs_extraction = True
            print(f"pair generation: preserved incomplete NetVLAD file at {archive}; re-extracting", flush=True)
    if needs_extraction:
        start = time.perf_counter()
        extract_features.main(extract_features.confs["netvlad"], image_dir, output_dir,
                              image_list=image_names, feature_path=descriptor_path)
        descriptor_seconds = time.perf_counter() - start
    with h5py.File(descriptor_path, "r") as descriptors:
        invalid_descriptors = set(descriptors.keys()) != selected
        if not invalid_descriptors:
            for name in selected:
                if "global_descriptor" not in descriptors[name]:
                    invalid_descriptors = True
                    break
                descriptor = descriptors[name]["global_descriptor"]
                if (descriptor.shape != (4096,) or not np.issubdtype(descriptor.dtype, np.number)
                        or not np.isfinite(descriptor[:]).all()):
                    invalid_descriptors = True
                    break
        if invalid_descriptors:
            raise RuntimeError("NetVLAD descriptor file does not exactly cover selected references")
    start = time.perf_counter()
    if retrieval_top_k:
        descriptors = pairs_from_retrieval.get_descriptors(image_names, descriptor_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        scores = torch.einsum("id,jd->ij", descriptors.to(device), descriptors.to(device))
        invalid = np.eye(len(image_names), dtype=bool)
        ranked = pairs_from_retrieval.pairs_from_score_matrix(
            scores, invalid, min(retrieval_top_k, max(0, len(image_names) - 1)), min_score=None)
        retrieval_directed = [(image_names[i], image_names[j]) for i, j in ranked]
    else:
        retrieval_directed = []
    retrieval_seconds = time.perf_counter() - start

    ordered, counts = compose_pairs(image_names, temporal_neighbors, retrieval_directed, additional_pairs)
    pairs_path = output_dir / "map_pairs.txt"
    pairs_path.write_text("".join(f"{a} {b}\n" for a, b in ordered))
    details = {
        "strategy": "hybrid", "temporal_neighbors": temporal_neighbors,
        "retrieval_top_k": retrieval_top_k, "reference_images": len(image_names),
        **counts, "retrieval_directed_pairs": len(retrieval_directed),
        "additional_pairs": [list(pair) for pair in (additional_pairs or [])],
        "final_unique_pairs": len(ordered),
        "exhaustive_possible_pairs": len(image_names) * (len(image_names) - 1) // 2,
        "candidate_reduction_percent": (100 * (1 - len(ordered) /
            (len(image_names) * (len(image_names) - 1) / 2)) if len(image_names) > 1 else 0.0),
        "descriptor_seconds": descriptor_seconds, "retrieval_and_pair_generation_seconds": retrieval_seconds,
        "pair_file": str(pairs_path),
    }
    (output_dir / "pair_generation_statistics.json").write_text(json.dumps(details, indent=2, sort_keys=True) + "\n")
    return details
