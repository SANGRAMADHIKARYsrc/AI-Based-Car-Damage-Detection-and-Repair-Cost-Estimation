"""Phase 7 — Vehicle Damage Severity Classifier Training Script.

Trains 3-class severity classifier (minor, moderate, severe) on data3a.
- Stratified 70/15/15 split
- Pretrained ResNet18 transfer learning
- PyTorch AMP mixed precision on RTX 2050 GPU
- CosineAnnealingLR & early stopping
- Saves checkpoints and training curves to models/severity/phase7_severity_model/
"""

import argparse
import gc
import json
import os
import platform
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.dataset import (
    SEVERITY_CLASSES,
    SeverityDataset,
    get_severity_transforms,
    prepare_stratified_severity_splits,
)
from src.severity.model import DamageSeverityClassifier
from src.severity.ordinal import (
    CoralSeverityClassifier,
    compute_ordinal_metrics,
    coral_logits_to_class,
    coral_loss,
)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


HEAVY_MODERN_BACKBONES = {"convnext_tiny", "convnext_small", "swin_t", "efficientnet_v2_s"}


def build_optimizer_param_groups(
    model: nn.Module,
    lr: float,
    backbone_lr_mult: float = 1.0,
    weight_decay: float = 1e-4,
):
    """Separate pretrained backbone weights from head parameters for stable fine-tuning."""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    if not backbone_params:
        return [{"params": head_params, "lr": lr, "weight_decay": weight_decay}]
    return [
        {"params": backbone_params, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
        {"params": head_params, "lr": lr, "weight_decay": weight_decay},
    ]


def build_warmup_cosine_scheduler(
    optimizer,
    total_epochs: int,
    warmup_epochs: int = 0,
    base_lr: float = 1e-4,
):
    """Chain linear warmup into cosine decay when warmup_epochs > 0."""
    if warmup_epochs > 0 and total_epochs > warmup_epochs:
        warmup = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=base_lr * 0.01,
        )
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    return CosineAnnealingLR(optimizer, T_max=max(total_epochs, 1), eta_min=base_lr * 0.01)


def resolve_locked_severity_splits(
    meta_path: Path,
    split_csv: Path,
    split_seed: int = 42,
) -> pd.DataFrame:
    """Return an existing frozen severity split CSV without overwriting it across training seeds."""
    split_path = Path(split_csv)
    if split_path.exists():
        return pd.read_csv(split_path)
    stratified_df = prepare_stratified_severity_splits(meta_path, seed=split_seed)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    stratified_df.to_csv(split_path, index=False)
    return stratified_df


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    loss_type: str = "ce",
    grad_accum: int = 1,
):
    model.train()
    running_loss = 0.0
    all_preds, all_targets = [], []
    accum_steps = max(int(grad_accum), 1)
    total_batches = len(loader)

    optimizer.zero_grad(set_to_none=True)
    for step_idx, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
            logits = model(images)
            raw_loss = criterion(logits, targets)
            loss = raw_loss / accum_steps

        scaler.scale(loss).backward()
        if step_idx % accum_steps == 0 or step_idx == total_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += raw_loss.item() * images.size(0)
        preds = coral_logits_to_class(logits) if loss_type == "coral" else torch.argmax(logits, dim=1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())

    return running_loss / len(loader.dataset), accuracy_score(all_targets, all_preds)


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device, loss_type: str = "ce"):
    model.eval()
    running_loss = 0.0
    all_preds, all_targets = [], []

    with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            running_loss += loss.item() * images.size(0)
            preds = coral_logits_to_class(logits) if loss_type == "coral" else torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    val_loss = running_loss / len(loader.dataset)
    ord_m = compute_ordinal_metrics(np.array(all_targets), np.array(all_preds))
    per_class_f1 = f1_score(all_targets, all_preds, average=None, zero_division=0)

    res = {
        "loss": float(val_loss),
        **ord_m,
        "f1_minor": float(per_class_f1[0]),
        "f1_moderate": float(per_class_f1[1]),
        "f1_severe": float(per_class_f1[2]),
    }
    return res


def plot_curves(history: pd.DataFrame, save_path: Path):
    plt.figure(figsize=(11, 4.5))

    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_loss"], label="Train Loss", color="royalblue", lw=2)
    plt.plot(history["epoch"], history["val_loss"], label="Val Loss", color="crimson", lw=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Severity Classifier — Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], history["train_acc"], label="Train Acc", color="royalblue", lw=2)
    plt.plot(history["epoch"], history["val_acc"], label="Val Acc", color="seagreen", lw=2)
    plt.plot(history["epoch"], history["val_macro_f1"], label="Val Macro F1", color="darkorange", lw=2)
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Severity Classifier — Accuracy & F1")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def train(args):
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    epochs = args.epochs or cfg["training"]["epochs"]
    batch_size = args.batch_size or cfg["training"]["batch_size"]
    lr = args.lr or cfg["training"]["learning_rate"]
    backbone_name = args.backbone or cfg["model"].get("backbone", "resnet18")
    seed = args.seed if args.seed is not None else cfg["training"].get("random_seed", 42)
    patience = getattr(args, "patience", None) or cfg["training"].get("patience", 10 if backbone_name in HEAVY_MODERN_BACKBONES else 8)
    img_size = args.img_size or cfg["training"].get("image_size", 224)
    use_randaugment = bool(getattr(args, "randaugment", False) or cfg["training"].get("use_randaugment", False))
    backbone_lr_mult = (
        args.backbone_lr_mult
        if getattr(args, "backbone_lr_mult", None) is not None
        else (0.2 if backbone_name in HEAVY_MODERN_BACKBONES else 1.0)
    )
    weight_decay = (
        args.weight_decay
        if getattr(args, "weight_decay", None) is not None
        else (0.02 if backbone_name in HEAVY_MODERN_BACKBONES else cfg["training"].get("weight_decay", 1e-4))
    )
    warmup_epochs = (
        args.warmup_epochs
        if getattr(args, "warmup_epochs", None) is not None
        else (3 if backbone_name in HEAVY_MODERN_BACKBONES else 0)
    )
    num_workers = int(getattr(args, "num_workers", 0) or 0)
    loss_type = args.loss

    cfg = {
        **cfg,
        "model": {**cfg["model"], "backbone": backbone_name},
        "training": {
            **cfg["training"],
            "image_size": img_size,
            "use_randaugment": use_randaugment,
            "backbone_lr_mult": backbone_lr_mult,
            "weight_decay": weight_decay,
            "warmup_epochs": warmup_epochs,
        },
    }

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"[Phase 7] Severity Training Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # 1. Locked dataset splits (preserve exact train/val/test membership across seeds)
    meta_path = PROJECT_ROOT / cfg["dataset"]["source"]
    split_csv_arg = getattr(args, "split_csv", None) or "data/processed/severity_metadata_stratified.csv"
    strat_meta_path = Path(split_csv_arg)
    if not strat_meta_path.is_absolute():
        strat_meta_path = PROJECT_ROOT / strat_meta_path
    split_seed = int(getattr(args, "split_seed", 42) or 42)
    stratified_df = resolve_locked_severity_splits(meta_path, strat_meta_path, split_seed=split_seed)
    grad_accum = max(int(getattr(args, "grad_accum", 1) or 1), 1)
    from src.experiments.run_register import sha256_file
    split_sha256 = sha256_file(strat_meta_path) if strat_meta_path.exists() else None

    train_tf = get_severity_transforms(img_size=img_size, is_train=True, use_randaugment=use_randaugment)
    val_tf = get_severity_transforms(img_size=img_size, is_train=False)

    train_ds = SeverityDataset(stratified_df, split="train", transform=train_tf, project_root=PROJECT_ROOT)
    val_ds = SeverityDataset(stratified_df, split="val", transform=val_tf, project_root=PROJECT_ROOT)

    print(f"[Phase 7] Split: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(stratified_df[stratified_df['split_stratified']=='test'])}", flush=True)
    print(f"  Train classes: {train_ds.get_class_counts()}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True if device.type == "cuda" else False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True if device.type == "cuda" else False)

    # 2. Model & Optimization
    model_cls = CoralSeverityClassifier if loss_type == "coral" else DamageSeverityClassifier
    model = model_cls(
        backbone_name=backbone_name,
        num_classes=3,
        pretrained=cfg["model"].get("pretrained", True),
        dropout_rate=cfg["model"].get("dropout_rate", 0.3),
        hidden_dim=cfg["model"].get("hidden_dim", 128),
    ).to(device)

    label_smooth = cfg["training"].get("label_smoothing", 0.05)
    criterion = coral_loss if loss_type == "coral" else nn.CrossEntropyLoss(label_smoothing=label_smooth)
    param_groups = build_optimizer_param_groups(
        model,
        lr=lr,
        backbone_lr_mult=backbone_lr_mult,
        weight_decay=weight_decay,
    )
    optimizer = AdamW(param_groups)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_epochs=epochs,
        warmup_epochs=warmup_epochs,
        base_lr=lr,
    )
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu")

    default_dir = "phase7_ordinal_model" if loss_type == "coral" else "phase7_severity_model"
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "models" / "severity" / default_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = "best_ordinal_model.pt" if loss_type == "coral" else "best_severity_model.pt"
    best_weights_path = out_dir / ckpt_name

    print(f"\n[Phase 7] Starting training ({loss_type.upper()}): {epochs} epochs, batch_size={batch_size}, lr={lr}, backbone={backbone_name}", flush=True)
    print("-" * 75, flush=True)

    best_score = -1.0
    patience_cnt = 0
    history = []
    start_t = time.time()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, loss_type=loss_type, grad_accum=grad_accum
        )
        v_res = evaluate_epoch(model, val_loader, criterion, device, loss_type=loss_type)
        scheduler.step()
        ep_sec = time.time() - ep_t0

        current_f1 = v_res["macro_f1"]
        current_acc = v_res["accuracy"]
        current_qwk = v_res["qwk"]
        select_metric = (0.5 * current_qwk + 0.5 * current_f1) if loss_type == "coral" else current_f1

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": v_res["loss"],
            "val_acc": current_acc,
            "val_macro_f1": current_f1,
            "val_qwk": current_qwk,
            "val_ordinal_mae": v_res["ordinal_mae"],
            "val_extreme_err": v_res["extreme_error_rate"],
            "f1_minor": v_res["f1_minor"],
            "f1_moderate": v_res["f1_moderate"],
            "f1_severe": v_res["f1_severe"],
            "lr": optimizer.param_groups[0]["lr"],
            "duration_sec": ep_sec,
        })

        if select_metric > best_score:
            best_score = select_metric
            patience_cnt = 0
            torch.save({
                "epoch": epoch,
                "seed": seed,
                "loss_type": loss_type,
                "split_csv": str(strat_meta_path),
                "split_csv_sha256": split_sha256,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": current_f1,
                "val_qwk": current_qwk,
                "val_accuracy": current_acc,
                "config": cfg,
                "classes": SEVERITY_CLASSES,
            }, best_weights_path)
            flag = "[BEST]"
        else:
            patience_cnt += 1
            flag = f"(patience: {patience_cnt}/{patience})"

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.3f} | "
            f"Val Acc: {current_acc:.3f} F1: {current_f1:.4f} QWK: {current_qwk:.4f} "
            f"MAE: {v_res['ordinal_mae']:.3f} Ext: {v_res['extreme_error_rate']:.3f} | "
            f"{ep_sec:.1f}s {flag}",
            flush=True,
        )

        if patience_cnt >= patience:
            print(f"\n[Phase 7] Early stopping at epoch {epoch}.", flush=True)
            break

    total_time = time.time() - start_t
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "results.csv", index=False)
    plot_curves(history_df, out_dir / "results.png")

    record = {
        "experiment": {**cfg["experiment"], "loss_type": loss_type, "seed": seed, "split_seed": split_seed},
        "dataset": {**cfg["dataset"], "split_csv": str(strat_meta_path), "split_csv_sha256": split_sha256},
        "model": cfg["model"],
        "training": {
            **cfg["training"],
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "total_epochs": len(history_df),
            "time_sec": round(total_time, 2),
        },
        "best_metrics": {
            "best_val_select_metric": float(best_score),
            "best_val_qwk": float(history_df["val_qwk"].max()),
            "best_val_macro_f1": float(history_df["val_macro_f1"].max()),
            "best_val_acc": float(history_df["val_acc"].max()),
        },
    }
    with open(out_dir / "experiment_record.json", "w") as f:
        json.dump(record, f, indent=2)

    print("-" * 75, flush=True)
    print(f"[Phase 7] Complete in {total_time:.1f}s. Best Val Score: {best_score:.4f}", flush=True)
    print(f"  Weights saved to: {best_weights_path}", flush=True)
    del model, optimizer, scaler, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="experiments/phase7_severity_assessment.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "coral"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--randaugment", action="store_true")
    parser.add_argument("--backbone-lr-mult", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--split-csv", type=str, default="data/processed/severity_metadata_stratified.csv")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()
    train(args)
