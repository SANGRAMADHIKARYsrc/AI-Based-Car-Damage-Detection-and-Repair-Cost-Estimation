"""Step 1 Runner: Multi-seed data3a severity reproduction, resolution/TTA decomposition & dedup audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiments.run_register import append_run_record, sha256_file
from src.severity.evaluate_severity import evaluate as evaluate_severity_ckpt, verify_metrics_from_predictions
from src.severity.train_severity import train as train_severity_ckpt
from src.utils.dataset_manifest import build_split_manifest_from_csv, find_cross_split_duplicates

SEEDS_DEFAULT: List[int] = [42, 123, 2026]
METRIC_KEYS: List[str] = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "qwk",
    "ordinal_mae",
    "extreme_error_rate",
]


def aggregate_seed_metrics(run_reports: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean, sample SD (ddof=1), min, and max across independent seed runs."""
    if not run_reports:
        raise ValueError("run_reports must not be empty.")
    keys = [
        k
        for k in METRIC_KEYS
        if all(k in r.get("overall_metrics", {}) for r in run_reports)
    ]
    if not keys:
        keys = sorted(run_reports[0].get("overall_metrics", {}).keys())

    summary: Dict[str, Any] = {
        "num_seeds": len(run_reports),
        "seeds": [int(r.get("seed", i)) for i, r in enumerate(run_reports)],
    }
    for key in keys:
        vals = np.asarray([float(r["overall_metrics"][key]) for r in run_reports], dtype=np.float64)
        summary[key] = {
            "mean": round(float(np.mean(vals)), 4),
            "sample_sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
            "values": [round(float(v), 4) for v in vals],
        }
    latencies = [float(r["latency_ms_per_image"]) for r in run_reports if "latency_ms_per_image" in r]
    if latencies:
        lat_arr = np.asarray(latencies, dtype=np.float64)
        summary["latency_ms_per_image"] = {
            "mean": round(float(np.mean(lat_arr)), 2),
            "sample_sd": round(float(np.std(lat_arr, ddof=1)) if len(lat_arr) > 1 else 0.0, 2),
        }
    return summary


def build_group_dedup_split_csv(
    split_csv: Path,
    audit_json: Path,
    out_dedup_csv: Path,
) -> Dict[str, Any]:
    """Produce a leakage-free copy of split_csv by excluding cross-split dup val/test rows."""
    df = pd.read_csv(split_csv)
    audit = json.loads(audit_json.read_text(encoding="utf-8"))

    train_paths = {
        str(r["relative_path"]).replace("\\", "/")
        for _, r in df[df["split_stratified"] == "train"].iterrows()
    }
    drop_rel_paths = set()
    for pair in audit.get("exact_sha256_cross_split", []) + audit.get("near_phash_cross_split", []):
        for p_str in pair.get("paths", []):
            p_obj = Path(p_str)
            try:
                rel = p_obj.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                rel = str(p_str).replace("\\", "/")
            if rel not in train_paths:
                drop_rel_paths.add(rel)

    rel_series = df["relative_path"].astype(str).str.replace("\\", "/", regex=False)
    clean_df = df[~rel_series.isin(drop_rel_paths)].reset_index(drop=True)
    out_dedup_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_dedup_csv, index=False)
    return {
        "original_rows": len(df),
        "dropped_val_test_cross_dup_rows": int(len(df) - len(clean_df)),
        "clean_rows": len(clean_df),
        "clean_splits": clean_df["split_stratified"].value_counts().to_dict(),
        "out_csv": str(out_dedup_csv.relative_to(REPO_ROOT).as_posix()) if out_dedup_csv.is_relative_to(REPO_ROOT) else str(out_dedup_csv),
    }


def _train_args_ns(
    backbone: str,
    img_size: int,
    seed: int,
    out_dir: Path,
    split_csv: Path,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    lr: float,
    randaugment: bool,
    device: str,
) -> SimpleNamespace:
    is_heavy = backbone in {"convnext_tiny", "convnext_small", "swin_t", "efficientnet_v2_s"}
    return SimpleNamespace(
        config=str(REPO_ROOT / "experiments" / "phase7_severity_assessment.yaml"),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        backbone=backbone,
        loss="coral",
        seed=seed,
        out_dir=str(out_dir),
        device=device,
        img_size=img_size,
        randaugment=randaugment,
        backbone_lr_mult=0.2 if is_heavy else 1.0,
        weight_decay=0.02 if is_heavy else 1e-4,
        warmup_epochs=3 if is_heavy else 0,
        patience=10 if is_heavy else 8,
        num_workers=0,
        grad_accum=grad_accum,
        split_csv=str(split_csv),
        split_seed=42,
    )


def _eval_and_register(
    ckpt_path: Path,
    out_dir: Path,
    prefix: str,
    split_name: str,
    split_csv: Path,
    img_size: int,
    tta: bool,
    device: str,
    run_id: str,
    register_jsonl: Path,
    notes: str,
) -> Dict[str, Any]:
    eval_ns = SimpleNamespace(
        weights=str(ckpt_path),
        split=split_name,
        out_prefix=prefix,
        out_dir=str(out_dir),
        batch_size=16,
        device=device,
        img_size=img_size,
        tta=tta,
        split_csv=str(split_csv),
    )
    rep = evaluate_severity_ckpt(eval_ns)
    preds_file = REPO_ROOT / rep["predictions_path"]
    preds_data = json.loads(preds_file.read_text(encoding="utf-8"))
    recalc = verify_metrics_from_predictions(preds_data)
    assert abs(recalc["accuracy"] - rep["overall_metrics"]["accuracy"]) <= 5e-4

    from src.experiments.run_register import collect_environment_metadata

    env = collect_environment_metadata(REPO_ROOT)
    append_run_record(
        register_jsonl,
        {
            "run_id": run_id,
            "track": "step1_severity",
            "git_sha": env["git_sha"],
            "data_version": f"data3a_{sha256_file(split_csv)[:12]}",
            "seed": rep["seed"],
            "checkpoint": rep["checkpoint"],
            "checkpoint_sha256": rep["checkpoint_sha256"],
            "metric_definition": "top1_acc + macro_f1 + qwk + ordinal_mae + extreme_err",
            "metrics": rep["overall_metrics"],
            "latency_ms": rep["latency_ms_per_image"],
            "output_path": str((out_dir / f"{prefix}_severity_report_{split_name}.json").relative_to(REPO_ROOT).as_posix()),
            "predictions_path": rep["predictions_path"],
            "notes": notes,
        },
    )
    return rep


def run_step1_suite(
    seeds: Sequence[int] = SEEDS_DEFAULT,
    device: str = "cuda",
    epochs_heavy: int = 35,
    epochs_r18: int = 25,
) -> Dict[str, Any]:
    """Run controlled 3-seed Step 1 severity reproduction and resolution/TTA ablation suite."""
    locked_csv = REPO_ROOT / "data" / "processed" / "severity_metadata_stratified.csv"
    dedup_csv = REPO_ROOT / "data" / "processed" / "severity_metadata_dedup_stratified.csv"
    audit_json = REPO_ROOT / "evaluation" / "phase_b" / "data3a_duplicate_audit.json"
    register_jsonl = REPO_ROOT / "evaluation" / "phase_b" / "run_register.jsonl"
    out_reports_dir = REPO_ROOT / "evaluation" / "phase_b_reports" / "severity_repro"
    out_reports_dir.mkdir(parents=True, exist_ok=True)

    if not audit_json.exists():
        manifest = build_split_manifest_from_csv(locked_csv, root_dir=REPO_ROOT)
        dups = find_cross_split_duplicates(manifest, phash_max_dist=4)
        audit_json.write_text(json.dumps({**manifest, **dups}, indent=2), encoding="utf-8")

    dedup_info = build_group_dedup_split_csv(locked_csv, audit_json, dedup_csv)
    print("[Step 1 Dedup Audit Split]", dedup_info, flush=True)

    configs = [
        {
            "key": "coral_resnet18_224",
            "label": "CORAL ResNet-18 (224)",
            "backbone": "resnet18",
            "img_size": 224,
            "epochs": epochs_r18,
            "batch_size": 32,
            "grad_accum": 1,
            "lr": 3e-4,
            "randaugment": False,
        },
        {
            "key": "coral_convnext_small_224",
            "label": "CORAL ConvNeXt-Small (224)",
            "backbone": "convnext_small",
            "img_size": 224,
            "epochs": epochs_heavy,
            "batch_size": 16,
            "grad_accum": 2,
            "lr": 2e-4,
            "randaugment": True,
        },
        {
            "key": "coral_convnext_small_384",
            "label": "CORAL ConvNeXt-Small (384)",
            "backbone": "convnext_small",
            "img_size": 384,
            "epochs": epochs_heavy,
            "batch_size": 8,
            "grad_accum": 4,
            "lr": 2e-4,
            "randaugment": True,
        },
    ]

    results: Dict[str, Any] = {
        "locked_split_csv": str(locked_csv.relative_to(REPO_ROOT).as_posix()),
        "locked_split_sha256": sha256_file(locked_csv),
        "dedup_split_info": dedup_info,
        "conditions": {},
        "dedup_test_sensitivity": {},
    }

    for cfg in configs:
        cond_key = cfg["key"]
        runs_test_no_tta: List[Dict[str, Any]] = []
        runs_val_no_tta: List[Dict[str, Any]] = []
        runs_test_tta: List[Dict[str, Any]] = []
        runs_dedup_test: List[Dict[str, Any]] = []

        for seed in seeds:
            ckpt_dir = REPO_ROOT / "models" / "severity" / "step1_repro" / f"{cond_key}_seed{seed}"
            ckpt_file = ckpt_dir / "best_ordinal_model.pt"
            record_file = ckpt_dir / "experiment_record.json"
            if not (ckpt_file.exists() and record_file.exists()):
                print(f"\n[Step 1 Train] {cond_key} seed={seed} -> {ckpt_dir}", flush=True)
                tr_ns = _train_args_ns(
                    backbone=cfg["backbone"],
                    img_size=cfg["img_size"],
                    seed=int(seed),
                    out_dir=ckpt_dir,
                    split_csv=locked_csv,
                    batch_size=cfg["batch_size"],
                    grad_accum=cfg["grad_accum"],
                    epochs=cfg["epochs"],
                    lr=cfg["lr"],
                    randaugment=cfg["randaugment"],
                    device=device,
                )
                train_severity_ckpt(tr_ns)

            # Evaluate val & locked test without TTA
            rep_val = _eval_and_register(
                ckpt_file, out_reports_dir, f"{cond_key}_s{seed}", "val",
                locked_csv, cfg["img_size"], False, device,
                f"step1-{cond_key}-s{seed}-val", register_jsonl, f"{cfg['label']} val",
            )
            rep_test = _eval_and_register(
                ckpt_file, out_reports_dir, f"{cond_key}_s{seed}", "test",
                locked_csv, cfg["img_size"], False, device,
                f"step1-{cond_key}-s{seed}-test", register_jsonl, f"{cfg['label']} test TTA=False",
            )
            runs_val_no_tta.append(rep_val)
            runs_test_no_tta.append(rep_test)

            # Evaluate same 384px checkpoint with TTA=True cleanly
            if cfg["img_size"] == 384:
                rep_tta = _eval_and_register(
                    ckpt_file, out_reports_dir, f"{cond_key}_s{seed}_tta", "test",
                    locked_csv, cfg["img_size"], True, device,
                    f"step1-{cond_key}-s{seed}-tta-test", register_jsonl, f"{cfg['label']} test TTA=True",
                )
                runs_test_tta.append(rep_tta)

                rep_dedup = _eval_and_register(
                    ckpt_file, out_reports_dir, f"{cond_key}_s{seed}_tta_dedup", "test",
                    dedup_csv, cfg["img_size"], True, device,
                    f"step1-{cond_key}-s{seed}-tta-dedup", register_jsonl, f"{cfg['label']} dedup-test TTA=True",
                )
                runs_dedup_test.append(rep_dedup)

        results["conditions"][cond_key] = {
            "label": cfg["label"],
            "tta": False,
            "val_aggregate": aggregate_seed_metrics(runs_val_no_tta),
            "test_aggregate": aggregate_seed_metrics(runs_test_no_tta),
            "per_seed_test": runs_test_no_tta,
        }
        if runs_test_tta:
            results["conditions"][f"{cond_key}_tta"] = {
                "label": f"{cfg['label']} + TTA",
                "tta": True,
                "test_aggregate": aggregate_seed_metrics(runs_test_tta),
                "per_seed_test": runs_test_tta,
            }
        if runs_dedup_test:
            results["dedup_test_sensitivity"][f"{cond_key}_tta"] = {
                "label": f"{cfg['label']} + TTA (Cross-Split Dedup Holdout)",
                "test_aggregate": aggregate_seed_metrics(runs_dedup_test),
                "per_seed_test": runs_dedup_test,
            }

    out_summary = REPO_ROOT / "evaluation" / "phase_b_reports" / "severity_repro_summary.json"
    out_summary.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Step 1 Complete] Saved aggregate 3-seed summary -> {out_summary}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 1 3-seed severity reproduction & ablations.")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs-heavy", type=int, default=35)
    parser.add_argument("--epochs-r18", type=int, default=25)
    args = parser.parse_args()
    run_step1_suite(
        seeds=args.seeds,
        device=args.device,
        epochs_heavy=args.epochs_heavy,
        epochs_r18=args.epochs_r18,
    )


if __name__ == "__main__":
    main()
