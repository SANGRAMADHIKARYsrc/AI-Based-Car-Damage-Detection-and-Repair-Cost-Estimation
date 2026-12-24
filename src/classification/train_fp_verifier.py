"""Phase B — 7-Class Predicted-Crop + Sobel Edge Background False-Positive Verifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.dataset import CLASS_NAMES

VERIFIER_CLASSES: List[str] = list(CLASS_NAMES) + ["background_fp"]
BACKGROUND_CLASS_IDX: int = len(VERIFIER_CLASSES) - 1  # 6

SUPPORTED_VERIFIER_BACKBONES = {
    "convnext_tiny",
    "convnext_small",
    "efficientnet_b0",
    "resnet50",
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def compute_box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two xyxy bounding boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    if inter <= 0.0:
        return 0.0
    area_a = max(ax2 - ax1, 0.0) * max(ay2 - ay1, 0.0)
    area_b = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_sobel_channel(crop_rgb: np.ndarray) -> np.ndarray:
    """Compute normalized [0, 1] Sobel edge magnitude highlighting paint creases and cracks."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    max_val = float(mag.max())
    if max_val > 1e-6:
        mag = mag / max_val
    return np.clip(mag, 0.0, 1.0).astype(np.float32)


def make_4ch_sobel_tensor(crop_rgb: np.ndarray, img_size: int = 224) -> torch.Tensor:
    """Resize RGB crop and append centered Sobel edge map into a (4, H, W) tensor."""
    resized = cv2.resize(crop_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    rgb_f = resized.astype(np.float32) / 255.0
    rgb_norm = (rgb_f - _IMAGENET_MEAN) / _IMAGENET_STD
    sobel = compute_sobel_channel(resized)
    sobel_norm = ((sobel - 0.5) / 0.25)[..., None]
    stacked = np.concatenate([rgb_norm, sobel_norm], axis=2)  # [H, W, 4]
    return torch.from_numpy(np.transpose(stacked, (2, 0, 1)).astype(np.float32))


def _adapt_first_conv_channels(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    if in_channels == conv.in_channels:
        return conv
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        copy_c = min(in_channels, conv.weight.shape[1])
        new_conv.weight[:, :copy_c] = conv.weight[:, :copy_c]
        if in_channels > conv.weight.shape[1]:
            mean_w = conv.weight.mean(dim=1, keepdim=True)
            for c_idx in range(conv.weight.shape[1], in_channels):
                new_conv.weight[:, c_idx : c_idx + 1] = mean_w
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class SobelFPVerifier(nn.Module):
    """4-channel RGB+Sobel 7-class verifier separating 6 damage types from background FPs."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        num_classes: int = 7,
        in_channels: int = 4,
        pretrained: bool = False,
        dropout_rate: float = 0.3,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if backbone_name not in SUPPORTED_VERIFIER_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Choose from {sorted(SUPPORTED_VERIFIER_BACKBONES)}"
            )
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.in_channels = in_channels

        if backbone_name == "convnext_tiny":
            w = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = models.convnext_tiny(weights=w)
            base.features[0][0] = _adapt_first_conv_channels(base.features[0][0], in_channels)
            in_feat = base.classifier[2].in_features
            base.classifier[2] = nn.Identity()
            self.backbone = base
        elif backbone_name == "convnext_small":
            w = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
            base = models.convnext_small(weights=w)
            base.features[0][0] = _adapt_first_conv_channels(base.features[0][0], in_channels)
            in_feat = base.classifier[2].in_features
            base.classifier[2] = nn.Identity()
            self.backbone = base
        elif backbone_name == "efficientnet_b0":
            w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=w)
            base.features[0][0] = _adapt_first_conv_channels(base.features[0][0], in_channels)
            in_feat = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.backbone = base
        else:  # resnet50
            w = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=w)
            base.conv1 = _adapt_first_conv_channels(base.conv1, in_channels)
            in_feat = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base

        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_feat, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def _crop_with_padding(
    image_rgb: np.ndarray,
    box_xyxy: Sequence[float],
    padding_ratio: float = 0.15,
) -> np.ndarray | None:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    px, py = bw * padding_ratio, bh * padding_ratio
    cx1 = max(int(np.floor(x1 - px)), 0)
    cy1 = max(int(np.floor(y1 - py)), 0)
    cx2 = min(int(np.ceil(x2 + px)), w)
    cy2 = min(int(np.ceil(y2 + py)), h)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return image_rgb[cy1:cy2, cx1:cx2]


def extract_predicted_crops_with_background(
    image_rgb: np.ndarray,
    pred_boxes: Sequence[Dict[str, Any]],
    gt_boxes: Sequence[Dict[str, Any]],
    tp_iou_thr: float = 0.50,
    bg_iou_thr: float = 0.10,
    padding_ratio: float = 0.15,
) -> List[Dict[str, Any]]:
    """Assign Stage-1 predicted crops to a GT damage class or background_fp (class 6)."""
    samples: List[Dict[str, Any]] = []
    for pred in pred_boxes:
        pbox = pred["bbox_xyxy"]
        best_iou = 0.0
        best_label: Optional[int] = None
        for gt in gt_boxes:
            iou = compute_box_iou(pbox, gt["bbox_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_label = int(gt["label"])

        if best_iou >= tp_iou_thr and best_label is not None:
            assigned_label = best_label
        elif best_iou < bg_iou_thr:
            assigned_label = BACKGROUND_CLASS_IDX
        else:
            # Ambiguous partial overlap -> exclude from training supervision
            continue

        crop = _crop_with_padding(image_rgb, pbox, padding_ratio=padding_ratio)
        if crop is None:
            continue
        samples.append(
            {
                "crop_rgb": crop,
                "label": assigned_label,
                "det_score": float(pred.get("score", 0.0)),
                "det_label": int(pred.get("label", 0)),
                "max_gt_iou": float(best_iou),
            }
        )
    return samples


def _score_predictions(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    preds_by_image: Dict[str, List[Dict[str, Any]]],
    clean_image_names: Set[str],
    iou_thr: float = 0.50,
) -> Dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    tp_by_cls: Dict[int, int] = {}
    fn_by_cls: Dict[int, int] = {}

    for img_name, gts in gt_by_image.items():
        preds = sorted(preds_by_image.get(img_name, []), key=lambda d: float(d["score"]), reverse=True)
        matched_gt: Set[int] = set()
        for pred in preds:
            best_iou = 0.0
            best_idx = -1
            for gi, gt in enumerate(gts):
                if gi in matched_gt or int(gt["label"]) != int(pred["label"]):
                    continue
                iou = compute_box_iou(pred["bbox_xyxy"], gt["bbox_xyxy"])
                if iou >= iou_thr and iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0:
                matched_gt.add(best_idx)
                cls_id = int(gts[best_idx]["label"])
                tp += 1
                tp_by_cls[cls_id] = tp_by_cls.get(cls_id, 0) + 1
            else:
                fp += 1
        for gi, gt in enumerate(gts):
            if gi not in matched_gt:
                cls_id = int(gt["label"])
                fn += 1
                fn_by_cls[cls_id] = fn_by_cls.get(cls_id, 0) + 1

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class_recall: Dict[str, float] = {}
    for cls_id in sorted(set(tp_by_cls) | set(fn_by_cls)):
        c_tp = tp_by_cls.get(cls_id, 0)
        c_fn = fn_by_cls.get(cls_id, 0)
        c_name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)
        per_class_recall[c_name] = round(float(c_tp / (c_tp + c_fn)) if (c_tp + c_fn) > 0 else 0.0, 4)

    if clean_image_names:
        zero_fp = sum(1 for name in clean_image_names if len(preds_by_image.get(name, [])) == 0)
        clean_spec = float(zero_fp / len(clean_image_names))
    else:
        clean_spec = 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "clean_specificity": clean_spec,
        "per_class_recall": per_class_recall,
    }


def compare_detector_vs_verified_e2e(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    det_preds_by_image: Dict[str, List[Dict[str, Any]]],
    verifier_probs_by_image: Dict[str, List[Sequence[float]]],
    clean_image_names: Optional[Set[str]] = None,
    bg_reject_thr: float = 0.50,
    cls_override_thr: float = 0.75,
    eval_iou_thr: float = 0.50,
    max_recall_drop: float = 0.01,
    guarded_classes: Sequence[int] = (0, 1),
) -> Dict[str, Any]:
    """Compare detector-only vs 7-class verified E2E F1 + clean specificity + recall guard."""
    clean_set = clean_image_names or set()
    det_metrics = _score_predictions(gt_by_image, det_preds_by_image, clean_set, iou_thr=eval_iou_thr)

    verified_preds: Dict[str, List[Dict[str, Any]]] = {}
    for img_name, preds in det_preds_by_image.items():
        probs_list = verifier_probs_by_image.get(img_name, [])
        kept: List[Dict[str, Any]] = []
        for idx, pred in enumerate(preds):
            if idx >= len(probs_list):
                kept.append(pred)
                continue
            probs = [float(p) for p in probs_list[idx]]
            bg_prob = probs[BACKGROUND_CLASS_IDX]
            if bg_prob >= bg_reject_thr:
                continue
            fg_probs = probs[:BACKGROUND_CLASS_IDX]
            best_fg_cls = int(np.argmax(fg_probs))
            best_fg_prob = fg_probs[best_fg_cls]
            out_label = best_fg_cls if best_fg_prob >= cls_override_thr else int(pred["label"])
            kept.append(
                {
                    **pred,
                    "label": out_label,
                    "score": float(pred["score"]) * (1.0 - bg_prob),
                }
            )
        verified_preds[img_name] = kept

    ver_metrics = _score_predictions(gt_by_image, verified_preds, clean_set, iou_thr=eval_iou_thr)

    recall_drops: Dict[str, float] = {}
    recall_guard_passed = True
    for cls_id in guarded_classes:
        c_name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)
        if c_name in det_metrics["per_class_recall"]:
            drop = float(det_metrics["per_class_recall"][c_name] - ver_metrics["per_class_recall"].get(c_name, 0.0))
            recall_drops[c_name] = round(drop, 4)
            if drop > max_recall_drop:
                recall_guard_passed = False

    improves = bool(
        recall_guard_passed
        and ver_metrics["f1"] > det_metrics["f1"]
        and ver_metrics["clean_specificity"] >= det_metrics["clean_specificity"]
    )
    return {
        "detector_only": det_metrics,
        "verified": ver_metrics,
        "guarded_recall_drops": recall_drops,
        "max_recall_drop_allowed": float(max_recall_drop),
        "recall_guard_passed": recall_guard_passed,
        "verifier_improves_e2e": improves,
    }


def tune_verifier_thresholds_on_val(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    det_preds_by_image: Dict[str, List[Dict[str, Any]]],
    verifier_probs_by_image: Dict[str, List[Sequence[float]]],
    clean_image_names: Optional[Set[str]] = None,
    candidate_thrs: Sequence[float] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90),
    max_recall_drop: float = 0.01,
    guarded_classes: Sequence[int] = (0, 1),
) -> Dict[str, Any]:
    """Grid-search bg_reject_thr strictly on val enforcing recall tolerance and F1 gain."""
    best_thr = float(candidate_thrs[0])
    best_res: Optional[Dict[str, Any]] = None
    best_score = -1e9
    sweep: List[Dict[str, Any]] = []

    for thr in candidate_thrs:
        res = compare_detector_vs_verified_e2e(
            gt_by_image=gt_by_image,
            det_preds_by_image=det_preds_by_image,
            verifier_probs_by_image=verifier_probs_by_image,
            clean_image_names=clean_image_names,
            bg_reject_thr=float(thr),
            max_recall_drop=max_recall_drop,
            guarded_classes=guarded_classes,
        )
        sweep.append({"bg_reject_thr": float(thr), **res})
        score = res["verified"]["f1"] + (1.0 if res["verifier_improves_e2e"] else 0.0) + 0.05 * res["verified"]["clean_specificity"]
        if res["recall_guard_passed"] and score > best_score:
            best_score = score
            best_thr = float(thr)
            best_res = res

    if best_res is None:
        best_thr = float(candidate_thrs[-1])
        best_res = sweep[-1]
    return {
        "best_bg_reject_thr": best_thr,
        "best_result": best_res,
        "sweep": sweep,
    }


class PredictedCropDataset(torch.utils.data.Dataset):
    """Dataset of Stage-1 predicted damage & background-FP crops yielding 4-ch RGB+Sobel tensors."""

    def __init__(
        self,
        samples: Sequence[Dict[str, Any]],
        img_size: int = 224,
        is_train: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.img_size = int(img_size)
        self.is_train = bool(is_train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        crop = sample["crop_rgb"]
        if self.is_train and torch.rand(1).item() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1])
        tensor = make_4ch_sobel_tensor(crop, img_size=self.img_size)
        return tensor, int(sample["label"])


def fit_fp_verifier_model(
    train_samples: Sequence[Dict[str, Any]],
    val_samples: Sequence[Dict[str, Any]],
    out_ckpt: Path,
    backbone_name: str = "convnext_small",
    img_size: int = 224,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-4,
    pretrained: bool = True,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Train 7-class 4-channel SobelFPVerifier on predicted crops and save best val checkpoint."""
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_ds = PredictedCropDataset(train_samples, img_size=img_size, is_train=True)
    va_ds = PredictedCropDataset(val_samples, img_size=img_size, is_train=False)
    tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = torch.utils.data.DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    counts = np.bincount([int(s["label"]) for s in train_samples], minlength=len(VERIFIER_CLASSES))
    weights = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    if weights.sum() > 0:
        weights = weights / weights.mean()
    class_w = torch.tensor(weights, dtype=torch.float32, device=dev)

    model = SobelFPVerifier(
        backbone_name=backbone_name,
        num_classes=len(VERIFIER_CLASSES),
        in_channels=4,
        pretrained=pretrained,
    ).to(dev)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda" if dev.type == "cuda" else "cpu")

    best_val_acc = -1.0
    out_ckpt = Path(out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda" if dev.type == "cuda" else "cpu"):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                preds = torch.argmax(model(xb), dim=1)
                correct += int((preds == yb).sum().item())
                total += int(yb.numel())
        val_acc = float(correct / max(total, 1))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone_name": backbone_name,
                    "img_size": img_size,
                    "val_acc": best_val_acc,
                    "classes": VERIFIER_CLASSES,
                },
                out_ckpt,
            )

    return {"epochs_trained": epochs, "best_val_acc": best_val_acc, "ckpt_path": str(out_ckpt)}


@torch.no_grad()
def predict_crop_probs_by_image(
    ckpt_path: Path,
    images_dir: Path,
    det_preds_by_image: Dict[str, List[Dict[str, Any]]],
    padding_ratio: float = 0.15,
    batch_size: int = 32,
    device: Optional[str] = None,
) -> Dict[str, List[List[float]]]:
    """Run SobelFPVerifier on predicted crops for each image and return 7-class probability vectors."""
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
    model = SobelFPVerifier(
        backbone_name=ckpt.get("backbone_name", "convnext_small"),
        num_classes=len(VERIFIER_CLASSES),
        in_channels=4,
        pretrained=False,
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    img_size = int(ckpt.get("img_size", 224))

    tensors: List[torch.Tensor] = []
    index_map: List[Tuple[str, int]] = []
    out_probs: Dict[str, List[List[float]]] = {
        img_name: [[1.0 / len(VERIFIER_CLASSES)] * len(VERIFIER_CLASSES) for _ in preds]
        for img_name, preds in det_preds_by_image.items()
    }

    for img_name, preds in det_preds_by_image.items():
        if not preds:
            continue
        img_p = Path(images_dir) / img_name
        if not img_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for idx, pred in enumerate(preds):
            crop = _crop_with_padding(rgb, pred["bbox_xyxy"], padding_ratio=padding_ratio)
            if crop is not None:
                tensors.append(make_4ch_sobel_tensor(crop, img_size=img_size))
                index_map.append((img_name, idx))

    if tensors:
        probs_all: List[np.ndarray] = []
        for start in range(0, len(tensors), batch_size):
            batch_t = torch.stack(tensors[start : start + batch_size]).to(dev)
            logits = model(batch_t)
            probs_all.append(torch.softmax(logits, dim=-1).cpu().numpy())
        merged = np.concatenate(probs_all, axis=0)
        for (img_name, pred_idx), p_vec in zip(index_map, merged):
            out_probs[img_name][pred_idx] = [float(v) for v in p_vec]

    return out_probs


def load_coco_boxes_by_filename(
    coco_gt_json: Path,
    coco_preds_json: Optional[Path] = None,
    min_score: float = 0.0,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    """Load COCO GT annotations and optional predictions keyed by image filename as xyxy 0-indexed boxes."""
    gt_data = json.loads(Path(coco_gt_json).read_text(encoding="utf-8"))
    cats = sorted(gt_data.get("categories", []), key=lambda c: int(c["id"]))
    cat_id_to_0idx = {int(c["id"]): idx for idx, c in enumerate(cats)}
    id_to_name = {int(img["id"]): str(img["file_name"]) for img in gt_data.get("images", [])}

    gt_by_image: Dict[str, List[Dict[str, Any]]] = {name: [] for name in id_to_name.values()}
    for ann in gt_data.get("annotations", []):
        img_name = id_to_name.get(int(ann["image_id"]))
        if not img_name:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        cls_0 = cat_id_to_0idx.get(int(ann["category_id"]), int(ann["category_id"]) - 1)
        gt_by_image[img_name].append({"bbox_xyxy": [x, y, x + w, y + h], "label": cls_0})

    preds_by_image: Dict[str, List[Dict[str, Any]]] = {name: [] for name in id_to_name.values()}
    if coco_preds_json is not None and Path(coco_preds_json).exists():
        raw_preds = json.loads(Path(coco_preds_json).read_text(encoding="utf-8"))
        for pred in raw_preds:
            score = float(pred.get("score", 0.0))
            if score < min_score:
                continue
            img_name = id_to_name.get(int(pred["image_id"]))
            if not img_name:
                continue
            x, y, w, h = [float(v) for v in pred["bbox"]]
            cls_0 = cat_id_to_0idx.get(int(pred["category_id"]), int(pred["category_id"]) - 1)
            preds_by_image[img_name].append(
                {"bbox_xyxy": [x, y, x + w, y + h], "label": cls_0, "score": score}
            )

    return gt_by_image, preds_by_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test or run 7-class Sobel FP verifier check.")
    parser.add_argument("--backbone", default="convnext_tiny", choices=sorted(SUPPORTED_VERIFIER_BACKBONES))
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    model = SobelFPVerifier(backbone_name=args.backbone, pretrained=False)
    n_params = sum(p.numel() for p in model.parameters())
    payload = {"backbone": args.backbone, "num_classes": 7, "in_channels": 4, "params": n_params}
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
