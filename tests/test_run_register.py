"""TDD tests for baseline/run register and CSV cross-split duplicate auditing."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_csv_cross_split_duplicate_audit_detects_exact_and_clean(tmp_path: Path):
    from src.utils.dataset_manifest import build_split_manifest_from_csv, find_cross_split_duplicates

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    arr = np.random.default_rng(7).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    arr2 = np.random.default_rng(8).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_dir / "tr.jpg")
    Image.fromarray(arr).save(img_dir / "te_dup.jpg")
    Image.fromarray(arr2).save(img_dir / "va_ok.jpg")

    csv_path = tmp_path / "splits.csv"
    pd.DataFrame(
        [
            {"relative_path": "imgs/tr.jpg", "split_stratified": "train"},
            {"relative_path": "imgs/va_ok.jpg", "split_stratified": "val"},
            {"relative_path": "imgs/te_dup.jpg", "split_stratified": "test"},
        ]
    ).to_csv(csv_path, index=False)

    manifest = build_split_manifest_from_csv(csv_path, root_dir=tmp_path)
    assert manifest["total_images"] == 3
    assert manifest["splits"] == {"train": 1, "val": 1, "test": 1}

    dups = find_cross_split_duplicates(manifest, phash_max_dist=4)
    assert dups["num_exact_dups"] == 1
    assert dups["exact_sha256_cross_split"][0]["splits"] == ["test", "train"]


def test_run_register_builds_baseline_and_appends_deduped_runs(tmp_path: Path):
    from src.experiments.run_register import append_run_record, build_baseline_register

    # Create tiny mock checkpoint + split
    ckpt = tmp_path / "models" / "dummy.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"mock-weights")
    split_csv = tmp_path / "data" / "splits.csv"
    split_csv.parent.mkdir(parents=True)
    split_csv.write_text("id,split\n1,train\n", encoding="utf-8")

    reg_path = tmp_path / "eval" / "baseline_register.json"
    reg = build_baseline_register(
        repo_root=tmp_path,
        out_json=reg_path,
        artifact_globs=["models/**/*.pt", "data/*.csv"],
    )
    assert reg_path.exists()
    assert len(reg["artifacts"]) == 2
    assert all(len(a["sha256"]) == 64 for a in reg["artifacts"])

    jsonl = tmp_path / "eval" / "run_register.jsonl"
    rec1 = {
        "run_id": "sev-r18-s42",
        "track": "severity",
        "git_sha": "0aa16df",
        "data_version": "data3a_v1",
        "seed": 42,
        "checkpoint": str(ckpt),
        "metric_definition": "top1_acc + qwk",
        "metrics": {"accuracy": 0.7061, "qwk": 0.7354},
        "latency_ms": 3.5,
        "output_path": "eval/out1.json",
    }
    append_run_record(jsonl, rec1)
    append_run_record(jsonl, {**rec1, "metrics": {"accuracy": 0.71, "qwk": 0.74}})
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["metrics"]["accuracy"] == 0.71

    with pytest.raises(ValueError, match="Missing required"):
        append_run_record(jsonl, {"run_id": "bad"})
