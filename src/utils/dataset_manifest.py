"""Dataset manifest builder and cross-split exact/perceptual duplicate detector."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import imagehash
from PIL import Image

IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_image_record(split_name: str, img_path: Path) -> Dict[str, Any]:
    """Compute SHA-256, dimensions, and pHash record for one image."""
    sha = _file_sha256(img_path)
    with Image.open(img_path) as im:
        width, height = im.size
        phash_hex = str(imagehash.phash(im.convert("RGB")))
    return {
        "split": split_name,
        "path": str(img_path),
        "file_name": img_path.name,
        "width": width,
        "height": height,
        "sha256": sha,
        "phash": phash_hex,
    }


def build_split_manifest(
    split_dirs: Dict[str, Path],
    out_json: Path | None = None,
) -> Dict[str, Any]:
    """Scan split directories and record SHA-256 and pHash hashes for leakage auditing."""
    records: List[Dict[str, Any]] = []
    split_counts: Dict[str, int] = {}

    for split_name, root_dir in split_dirs.items():
        root = Path(root_dir)
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        split_counts[split_name] = len(files)
        for img_path in files:
            records.append(_hash_image_record(split_name, img_path))

    manifest = {
        "total_images": len(records),
        "splits": split_counts,
        "records": records,
    }
    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_split_manifest_from_csv(
    csv_path: Path,
    root_dir: Path | None = None,
    split_col: str = "split_stratified",
    path_col: str = "relative_path",
    out_json: Path | None = None,
) -> Dict[str, Any]:
    """Build SHA-256 and pHash manifest directly from a split metadata CSV."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    base_dir = Path(root_dir) if root_dir is not None else Path(csv_path).parent
    records: List[Dict[str, Any]] = []
    split_counts: Dict[str, int] = defaultdict(int)

    for _, row in df.iterrows():
        split_name = str(row[split_col])
        rel = str(row[path_col]).replace("\\", "/")
        img_path = Path(rel) if Path(rel).is_absolute() else (base_dir / rel)
        if not img_path.exists():
            continue
        split_counts[split_name] += 1
        records.append(_hash_image_record(split_name, img_path))

    manifest = {
        "total_images": len(records),
        "splits": dict(split_counts),
        "records": records,
    }
    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def find_cross_split_duplicates(
    manifest: Dict[str, Any],
    phash_max_dist: int = 4,
) -> Dict[str, Any]:
    """Identify exact SHA-256 and near-duplicate pHash pairs across distinct splits."""
    records = manifest.get("records", [])
    by_sha: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_sha[rec["sha256"]].append(rec)

    exact_cross: List[Dict[str, Any]] = []
    for sha, group in by_sha.items():
        splits = sorted({r["split"] for r in group})
        if len(splits) > 1:
            exact_cross.append(
                {
                    "sha256": sha,
                    "splits": splits,
                    "paths": [r["path"] for r in group],
                }
            )

    parsed_hashes = [(rec, imagehash.hex_to_hash(rec["phash"])) for rec in records]
    near_cross: List[Dict[str, Any]] = []
    for i in range(len(parsed_hashes)):
        rec_a, hash_a = parsed_hashes[i]
        for j in range(i + 1, len(parsed_hashes)):
            rec_b, hash_b = parsed_hashes[j]
            if rec_a["split"] == rec_b["split"]:
                continue
            dist = int(hash_a - hash_b)
            if dist <= phash_max_dist:
                near_cross.append(
                    {
                        "splits": sorted([rec_a["split"], rec_b["split"]]),
                        "paths": [rec_a["path"], rec_b["path"]],
                        "hamming_distance": dist,
                    }
                )

    return {
        "exact_sha256_cross_split": exact_cross,
        "near_phash_cross_split": near_cross,
        "num_exact_dups": len(exact_cross),
        "num_near_dups": len(near_cross),
    }
