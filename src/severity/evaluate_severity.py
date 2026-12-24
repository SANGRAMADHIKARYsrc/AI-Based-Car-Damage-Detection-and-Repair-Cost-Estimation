"""Phase 7 — Damage Severity Evaluation Benchmark.

Evaluates trained severity model on held-out split (default test N=245):
- Computes overall accuracy, macro F1, QWK, ordinal MAE, extreme error rate, per-class metrics
- Supports optional horizontal-flip TTA (--tta) and custom locked split CSV (--split-csv)
- Saves per-case predictions JSON and recalculates metrics directly from predictions for auditability
"""

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.run_register import sha256_file
from src.severity.dataset import (
    SEVERITY_CLASSES,
    SeverityDataset,
    get_severity_transforms,
)
from src.severity.model import DamageSeverityClassifier
from src.severity.ordinal import (
    CoralSeverityClassifier,
    compute_ordinal_metrics,
    coral_logits_to_probs,
    coral_probs_to_class,
)


def verify_metrics_from_predictions(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Independently recalculate accuracy, Macro-F1, QWK, and extreme error rate from saved rows."""
    if not predictions:
        raise ValueError("predictions list must not be empty.")
    y_true = np.asarray([int(r["y_true"]) for r in predictions], dtype=np.int64)
    y_pred = np.asarray([int(r["y_pred"]) for r in predictions], dtype=np.int64)
    ord_metrics = compute_ordinal_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    rep = classification_report(y_true, y_pred, target_names=SEVERITY_CLASSES, output_dict=True, zero_division=0)
    return {
        **ord_metrics,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(rep["weighted avg"]["f1-score"]),
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": {
            c: {
                "precision": round(float(rep[c]["precision"]), 4),
                "recall": round(float(rep[c]["recall"]), 4),
                "f1_score": round(float(rep[c]["f1-score"]), 4),
                "support": int(rep[c]["support"]),
            }
            for c in SEVERITY_CLASSES
        },
    }


def plot_cm(cm: np.ndarray, save_path: Path):
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SEVERITY_CLASSES, yticklabels=SEVERITY_CLASSES, ax=axes[0])
    axes[0].set_title("Severity Confusion Matrix (Counts)", fontsize=12)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=SEVERITY_CLASSES, yticklabels=SEVERITY_CLASSES, ax=axes[1])
    axes[1].set_title("Normalized Confusion Matrix (Recall)", fontsize=12)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate(args) -> Dict[str, Any]:
    model_path = Path(args.weights)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"[Phase 7] Evaluating on device: {device}", flush=True)

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    backbone = cfg.get("model", {}).get("backbone", "resnet18")
    img_size = args.img_size or cfg.get("training", {}).get("image_size", 224)
    loss_type = ckpt.get("loss_type", "ce")
    seed = ckpt.get("seed", cfg.get("training", {}).get("random_seed", 42))
    use_tta = bool(getattr(args, "tta", False))

    model_cls = CoralSeverityClassifier if loss_type == "coral" else DamageSeverityClassifier
    model = model_cls(
        backbone_name=backbone,
        num_classes=3,
        pretrained=False,
        dropout_rate=float(cfg.get("model", {}).get("dropout_rate", 0.3)),
        hidden_dim=int(cfg.get("model", {}).get("hidden_dim", 128)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    split_csv_arg = getattr(args, "split_csv", None) or "data/processed/severity_metadata_stratified.csv"
    strat_meta_path = Path(split_csv_arg)
    if not strat_meta_path.is_absolute():
        strat_meta_path = PROJECT_ROOT / strat_meta_path
    strat_df = pd.read_csv(strat_meta_path)
    split_sha256 = sha256_file(strat_meta_path)

    test_tf = get_severity_transforms(img_size=img_size, is_train=False)
    test_ds = SeverityDataset(strat_df, split=args.split, transform=test_tf, project_root=PROJECT_ROOT)
    print(
        f"[Phase 7] Loaded {len(test_ds)} images from split='{args.split}' "
        f"(loss={loss_type}, backbone={backbone}, img_size={img_size}, tta={use_tta})",
        flush=True,
    )

    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    total_infer_sec = 0.0
    amp_device = "cuda" if device.type == "cuda" else "cpu"

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=amp_device):
                logits = model(images)
                probs = coral_logits_to_probs(logits) if loss_type == "coral" else torch.softmax(logits, dim=-1)
                if use_tta:
                    logits_f = model(torch.flip(images, dims=[3]))
                    probs_f = coral_logits_to_probs(logits_f) if loss_type == "coral" else torch.softmax(logits_f, dim=-1)
                    probs = 0.5 * (probs + probs_f)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_infer_sec += time.perf_counter() - t0

            all_probs.append(probs.detach().cpu().numpy())
            all_targets.append(targets.numpy())

    probs_mat = np.concatenate(all_probs, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    preds_arr = (
        coral_probs_to_class(probs_mat)
        if loss_type == "coral"
        else np.argmax(probs_mat, axis=-1)
    )
    avg_latency = float((total_infer_sec / max(len(test_ds), 1)) * 1000.0)

    sub_df = test_ds.df.reset_index(drop=True)
    predictions_rows: List[Dict[str, Any]] = []
    for idx in range(len(sub_df)):
        row = sub_df.iloc[idx]
        predictions_rows.append(
            {
                "index": idx,
                "image_id": str(row.get("image_id", idx)),
                "relative_path": str(row.get("relative_path", "")).replace("\\", "/"),
                "y_true": int(targets_arr[idx]),
                "y_pred": int(preds_arr[idx]),
                "probs": [round(float(p), 6) for p in probs_mat[idx]],
            }
        )

    verified = verify_metrics_from_predictions(predictions_rows)
    cm = np.asarray(verified["confusion_matrix"], dtype=np.int64)
    rep = verified["per_class_metrics"]

    out_dir_arg = getattr(args, "out_dir", None)
    out_dir = Path(out_dir_arg) if out_dir_arg else (PROJECT_ROOT / "evaluation" / "severity")
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.out_prefix
    cm_path = out_dir / f"{prefix}_confusion_matrix_{args.split}.png"
    plot_cm(cm, cm_path)

    preds_path = out_dir / f"{prefix}_predictions_{args.split}.json"
    preds_path.write_text(json.dumps(predictions_rows, indent=2), encoding="utf-8")

    report_payload = {
        "evaluation_split": args.split,
        "backbone": backbone,
        "img_size": int(img_size),
        "loss_type": loss_type,
        "seed": int(seed),
        "tta_enabled": use_tta,
        "checkpoint": str(model_path.relative_to(PROJECT_ROOT).as_posix()) if model_path.is_relative_to(PROJECT_ROOT) else str(model_path),
        "checkpoint_sha256": sha256_file(model_path),
        "split_csv": str(strat_meta_path.relative_to(PROJECT_ROOT).as_posix()) if strat_meta_path.is_relative_to(PROJECT_ROOT) else str(strat_meta_path),
        "split_csv_sha256": split_sha256,
        "sample_count": len(test_ds),
        "latency_ms_per_image": round(avg_latency, 2),
        "overall_metrics": {
            "accuracy": round(verified["accuracy"], 4),
            "macro_f1": round(verified["macro_f1"], 4),
            "weighted_f1": round(verified["weighted_f1"], 4),
            "balanced_accuracy": verified["balanced_accuracy"],
            "qwk": verified["qwk"],
            "ordinal_mae": verified["ordinal_mae"],
            "extreme_error_rate": verified["extreme_error_rate"],
        },
        "per_class_metrics": rep,
        "confusion_matrix": verified["confusion_matrix"],
        "predictions_path": str(preds_path.relative_to(PROJECT_ROOT).as_posix()) if preds_path.is_relative_to(PROJECT_ROOT) else str(preds_path),
    }

    rep_path = out_dir / f"{prefix}_severity_report_{args.split}.json"
    rep_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 60, flush=True)
    print(f" Phase 7 Damage Severity Assessment — {args.split.upper()} ({loss_type.upper()}, {backbone}@{img_size}, tta={use_tta})", flush=True)
    print("=" * 60, flush=True)
    print(f" Accuracy         : {verified['accuracy'] * 100:.2f}% | Bal Acc: {verified['balanced_accuracy']*100:.2f}%", flush=True)
    print(f" Macro F1 Score   : {verified['macro_f1']:.4f} | QWK: {verified['qwk']:.4f}", flush=True)
    print(f" Ordinal MAE      : {verified['ordinal_mae']:.4f} | Extreme Err: {verified['extreme_error_rate']*100:.2f}%", flush=True)
    print(f" Inference Latency: {avg_latency:.2f} ms/image", flush=True)
    print("=" * 60, flush=True)
    print(f"Report saved to: {rep_path}", flush=True)
    print(f"Predictions saved to: {preds_path}", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="models/severity/phase7_severity_model/best_severity_model.pt")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--out-prefix", type=str, default="phase7")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--split-csv", type=str, default="data/processed/severity_metadata_stratified.csv")
    args = parser.parse_args()
    evaluate(args)
