"""Validation-tuned TTA & probabilistic ensemble evaluator for CORAL ordinal severity."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.dataset import (
    SeverityDataset,
    get_severity_transforms,
    prepare_stratified_severity_splits,
)
from src.severity.model import DamageSeverityClassifier
from src.severity.ordinal import (
    CoralSeverityClassifier,
    compute_ordinal_metrics,
    coral_logits_to_probs,
    coral_probs_to_class,
)


def combine_weighted_probs(
    prob_arrays: Sequence[np.ndarray],
    weights: Sequence[float],
) -> np.ndarray:
    """Linearly blend K-class probability matrices using non-negative normalized weights."""
    if not prob_arrays:
        raise ValueError("prob_arrays must not be empty.")
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != len(prob_arrays):
        raise ValueError("weights and prob_arrays length mismatch.")
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        raise ValueError("Sum of ensemble weights must be strictly positive.")
    w = w / w_sum

    blended = np.zeros_like(prob_arrays[0], dtype=np.float64)
    for weight, arr in zip(w, prob_arrays):
        blended += float(weight) * np.asarray(arr, dtype=np.float64)
    row_sums = np.clip(blended.sum(axis=-1, keepdims=True), 1e-8, None)
    return (blended / row_sums).astype(np.float32)


def _simplex_grid(n_models: int, step: float) -> List[Tuple[float, ...]]:
    n_steps = max(1, int(round(1.0 / step)))
    combos: List[Tuple[float, ...]] = []
    for raw in itertools.product(range(n_steps + 1), repeat=n_models):
        if sum(raw) == n_steps:
            combos.append(tuple(v / n_steps for v in raw))
    return combos


def _decode_probs(probs: np.ndarray, use_coral_decode: bool = True) -> np.ndarray:
    return coral_probs_to_class(probs) if use_coral_decode else np.argmax(probs, axis=-1)


def tune_ensemble_weights_on_val(
    val_probs_list: Sequence[np.ndarray],
    y_val: np.ndarray,
    step: float = 0.1,
    use_coral_decode: bool = True,
) -> Tuple[List[float], Dict[str, float]]:
    """Grid-search simplex weights on validation probabilities only (maximizing QWK + Macro F1)."""
    n_models = len(val_probs_list)
    if n_models == 1:
        y_pred = _decode_probs(val_probs_list[0], use_coral_decode=use_coral_decode)
        return [1.0], compute_ordinal_metrics(y_val, y_pred)

    best_weights: List[float] = [1.0 / n_models] * n_models
    best_score = -1e9
    best_metrics: Dict[str, float] = {}

    for cand in _simplex_grid(n_models, step=step):
        blended = combine_weighted_probs(val_probs_list, cand)
        y_pred = _decode_probs(blended, use_coral_decode=use_coral_decode)
        metrics = compute_ordinal_metrics(y_val, y_pred)
        idx = np.arange(len(y_val))
        nll = float(-np.mean(np.log(np.clip(blended[idx, y_val], 1e-6, 1.0))))
        score = 0.5 * metrics["qwk"] + 0.5 * metrics["macro_f1"] - 1e-3 * nll
        if score > best_score:
            best_score = score
            best_weights = list(cand)
            best_metrics = metrics

    return best_weights, best_metrics


@torch.no_grad()
def predict_probs_with_tta(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_type: str = "coral",
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference with optional horizontal-flip TTA, returning (probs, targets)."""
    model.eval()
    probs_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []

    amp_device = "cuda" if device.type == "cuda" else "cpu"
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=amp_device):
            logits = model(images)
            probs = coral_logits_to_probs(logits) if loss_type == "coral" else torch.softmax(logits, dim=-1)
            if use_tta:
                flipped = torch.flip(images, dims=[3])
                logits_f = model(flipped)
                probs_f = (
                    coral_logits_to_probs(logits_f)
                    if loss_type == "coral"
                    else torch.softmax(logits_f, dim=-1)
                )
                probs = 0.5 * (probs + probs_f)
        probs_all.append(probs.detach().cpu().numpy())
        targets_all.append(targets.numpy())

    return np.concatenate(probs_all, axis=0), np.concatenate(targets_all, axis=0)


def _load_ckpt_probs(
    ckpt_path: Path,
    split: str,
    strat_df,
    project_root: Path,
    device: torch.device,
    batch_size: int,
    use_tta: bool,
) -> Tuple[np.ndarray, np.ndarray, str]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    backbone = str(cfg.get("model", {}).get("backbone", ckpt_path.parent.name))
    img_size = int(cfg.get("training", {}).get("image_size", 224))
    loss_type = str(ckpt.get("loss_type", "coral"))

    cls_ctor = CoralSeverityClassifier if loss_type == "coral" else DamageSeverityClassifier
    model = cls_ctor(
        backbone_name=backbone,
        num_classes=3,
        pretrained=False,
        dropout_rate=float(cfg.get("model", {}).get("dropout_rate", 0.3)),
        hidden_dim=int(cfg.get("model", {}).get("hidden_dim", 128)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    tf = get_severity_transforms(img_size=img_size, is_train=False)
    ds = SeverityDataset(strat_df, split=split, transform=tf, project_root=project_root)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs, targets = predict_probs_with_tta(model, loader, device, loss_type=loss_type, use_tta=use_tta)
    return probs, targets, f"{backbone}@{img_size}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate single severity models (+TTA) and val-tuned ensemble.")
    parser.add_argument("--weights", nargs="+", required=True, help="List of checkpoint paths")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("evaluation/severity/phase_b_severity_ensemble_test.json"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import pandas as pd

    project_root = Path(__file__).resolve().parents[2]
    strat_csv = project_root / "data" / "processed" / "severity_metadata_stratified.csv"
    if strat_csv.exists():
        strat_df = pd.read_csv(strat_csv)
    else:
        strat_df = prepare_stratified_severity_splits(
            project_root / "data" / "processed" / "severity_metadata.csv",
            seed=42,
        )
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    val_probs_list: List[np.ndarray] = []
    test_probs_list: List[np.ndarray] = []
    labels: List[str] = []
    y_val = y_test = None
    single_test_metrics: Dict[str, Any] = {}

    for w_path in [Path(p) for p in args.weights]:
        if not w_path.exists():
            print(f"Skipping missing checkpoint: {w_path}")
            continue
        vp, yv, label = _load_ckpt_probs(w_path, "val", strat_df, project_root, device, args.batch_size, args.tta)
        tp, yt, _ = _load_ckpt_probs(w_path, "test", strat_df, project_root, device, args.batch_size, args.tta)
        val_probs_list.append(vp)
        test_probs_list.append(tp)
        labels.append(label)
        y_val = yv
        y_test = yt
        single_test_metrics[label] = compute_ordinal_metrics(yt, _decode_probs(tp, use_coral_decode=True))

    if not test_probs_list or y_val is None or y_test is None:
        raise FileNotFoundError("No valid checkpoints found for severity evaluation.")

    weights, val_ens_metrics = tune_ensemble_weights_on_val(val_probs_list, y_val, step=0.05, use_coral_decode=True)
    test_blended = combine_weighted_probs(test_probs_list, weights)
    test_ens_metrics = compute_ordinal_metrics(y_test, _decode_probs(test_blended, use_coral_decode=True))

    payload = {
        "tta_enabled": bool(args.tta),
        "checkpoints": labels,
        "single_models_test": single_test_metrics,
        "val_tuned_weights": {lbl: round(float(w), 4) for lbl, w in zip(labels, weights)},
        "ensemble_val": val_ens_metrics,
        "ensemble_test": test_ens_metrics,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
