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
) -> Dict[str, float]:
    tp = 0
    fp = 0
    fn = 0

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
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0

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
    }


def compare_detector_vs_verified_e2e(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    det_preds_by_image: Dict[str, List[Dict[str, Any]]],
    verifier_probs_by_image: Dict[str, List[Sequence[float]]],
    clean_image_names: Optional[Set[str]] = None,
    bg_reject_thr: float = 0.50,
    cls_override_thr: float = 0.75,
    eval_iou_thr: float = 0.50,
) -> Dict[str, Any]:
    """Compare detector-only vs 7-class verified end-to-end F1 + clean specificity (kill-switch)."""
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
    improves = bool(
        ver_metrics["f1"] > det_metrics["f1"]
        and ver_metrics["clean_specificity"] >= det_metrics["clean_specificity"]
    )
    return {
        "detector_only": det_metrics,
        "verified": ver_metrics,
        "verifier_improves_e2e": improves,
    }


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
