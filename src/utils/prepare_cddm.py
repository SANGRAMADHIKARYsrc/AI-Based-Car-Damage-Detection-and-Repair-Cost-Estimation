"""Prepare CDDM distant + close-up multi-view manifests with strict car_id isolation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set


def prepare_cddm_splits(
    records_by_split: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
) -> Dict[str, Any]:
    """Validate vehicle-level (car_id) disjointness across splits and save split manifests."""
    car_to_splits: Dict[str, Set[str]] = defaultdict(set)
    for split_name, records in records_by_split.items():
        for rec in records:
            if "car_id" not in rec or not str(rec["car_id"]).strip():
                raise ValueError(f"Record in split '{split_name}' is missing car_id: {rec}")
            car_to_splits[str(rec["car_id"])].add(split_name)

    overlapping = {
        car_id: sorted(splits)
        for car_id, splits in car_to_splits.items()
        if len(splits) > 1
    }
    if overlapping:
        raise ValueError(
            f"Leakage detected: car_id overlaps across CDDM splits: {overlapping}"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_counts: Dict[str, int] = {}
    for split_name, records in records_by_split.items():
        split_counts[split_name] = len(records)
        split_file = out_dir / f"{split_name}.json"
        split_file.write_text(json.dumps(records, indent=2), encoding="utf-8")

    summary = {
        "out_dir": str(out_dir),
        "splits": split_counts,
        "unique_cars": len(car_to_splits),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
