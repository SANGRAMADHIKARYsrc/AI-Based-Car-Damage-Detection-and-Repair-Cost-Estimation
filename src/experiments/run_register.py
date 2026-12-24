"""Reproducibility baseline register and append-safe experiment run logger."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIRED_RUN_FIELDS: Tuple[str, ...] = (
    "run_id",
    "track",
    "git_sha",
    "data_version",
    "seed",
    "checkpoint",
    "metric_definition",
    "metrics",
    "latency_ms",
    "output_path",
)

DEFAULT_ARTIFACT_GLOBS: List[str] = [
    "models/**/*.pt",
    "models/**/*.joblib",
    "data/processed/severity_metadata_stratified.csv",
    "data/processed/cost_features_train.csv",
    "data/processed/cost_features_val.csv",
    "data/processed/cost_features_test.csv",
    "evaluation/phase_b_reports/local_cardd_test_bbox_gt.json",
    "data/annotations/instances_vehide_val.json",
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment_metadata(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Capture git revision, Python/PyTorch versions, and GPU specs."""
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    env: Dict[str, Any] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["gpu_name"] = torch.cuda.get_device_name(0)
            env["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except Exception:
        pass
    try:
        import ultralytics

        env["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    return env


def build_baseline_register(
    repo_root: Path = REPO_ROOT,
    out_json: Optional[Path] = None,
    artifact_globs: Sequence[str] = DEFAULT_ARTIFACT_GLOBS,
) -> Dict[str, Any]:
    """Hash locked baseline checkpoints and split files into a manifest JSON."""
    root = Path(repo_root)
    seen: set[Path] = set()
    artifacts: List[Dict[str, Any]] = []

    for pattern in artifact_globs:
        for p in sorted(root.glob(pattern)):
            if not p.is_file() or p in seen:
                continue
            seen.add(p)
            rel = p.relative_to(root).as_posix()
            artifacts.append(
                {
                    "path": rel,
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )

    register = {
        "environment": collect_environment_metadata(root),
        "artifacts": artifacts,
    }
    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(register, indent=2), encoding="utf-8")
    return register


def append_run_record(
    register_jsonl: Path,
    record: Dict[str, Any],
    dedup_by_run_id: bool = True,
) -> Path:
    """Validate required fields and write an experiment run record to JSONL."""
    missing = [k for k in REQUIRED_RUN_FIELDS if k not in record]
    if missing:
        raise ValueError(f"Missing required run_register fields: {missing}")

    entry = dict(record)
    entry.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())

    ckpt_str = str(entry.get("checkpoint", ""))
    ckpt_path = Path(ckpt_str) if Path(ckpt_str).is_absolute() else (REPO_ROOT / ckpt_str)
    if ckpt_str and ckpt_path.is_file() and "checkpoint_sha256" not in entry:
        entry["checkpoint_sha256"] = sha256_file(ckpt_path)

    reg_path = Path(register_jsonl)
    reg_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    if reg_path.exists():
        for line in reg_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if dedup_by_run_id:
        rows = [r for r in rows if r.get("run_id") != entry["run_id"]]
    rows.append(entry)

    reg_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return reg_path


def main() -> None:
    from src.utils.dataset_manifest import build_split_manifest_from_csv, find_cross_split_duplicates

    reg_out = REPO_ROOT / "evaluation" / "phase_b" / "baseline_register.json"
    reg = build_baseline_register(REPO_ROOT, out_json=reg_out)
    print(f"[Baseline Register] Recorded {len(reg['artifacts'])} artifacts -> {reg_out}")

    strat_csv = REPO_ROOT / "data" / "processed" / "severity_metadata_stratified.csv"
    if strat_csv.exists():
        sev_manifest = build_split_manifest_from_csv(
            strat_csv,
            root_dir=REPO_ROOT,
            out_json=REPO_ROOT / "evaluation" / "phase_b" / "data3a_split_manifest.json",
        )
        dups = find_cross_split_duplicates(sev_manifest, phash_max_dist=4)
        dup_summary = {
            "total_images": sev_manifest["total_images"],
            "splits": sev_manifest["splits"],
            **dups,
        }
        dup_out = REPO_ROOT / "evaluation" / "phase_b" / "data3a_duplicate_audit.json"
        dup_out.write_text(json.dumps(dup_summary, indent=2), encoding="utf-8")
        print(
            f"[data3a Audit] total={dup_summary['total_images']} splits={dup_summary['splits']} "
            f"exact_dups={dup_summary['num_exact_dups']} near_phash_dups={dup_summary['num_near_dups']}"
        )


if __name__ == "__main__":
    main()
