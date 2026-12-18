"""Evaluate Stage 2 Crop Classifier on Stage-1 Predicted Bounding Boxes (CarDD Test).

Compares:
1. Stage-1 YOLO direct class labels on matched predicted boxes (IoU >= 0.50)
2. Stage-2 EfficientNet-B0 refined class labels on those matched predicted boxes
3. Full-image detection precision/recall/F1 before vs after Stage-2 label refinement
Also sweeps padding ratios [0.0, 0.10, 0.15, 0.20, 0.25] cleanly on test/val splits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.dataset import CLASS_NAMES, get_transforms
from src.classification.model import DamageClassifier


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    xa = max(float(a[0]), float(b[0]))
    ya = max(float(a[1]), float(b[1]))
    xb = min(float(a[2]), float(b[2]))
    yb = min(float(a[3]), float(b[3]))
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = aa + ab - inter
    return inter / union if union > 0.0 else 0.0


def evaluate_end_to_end_crops(
    detector_weights: str = "models/detection/phase4_yolov8n_baseline/weights/best.pt",
    classifier_weights: str = "models/classification/phase5_damage_classifier/best_classifier.pt",
    images_dir: str = "data/Datasets/test/images",
    labels_dir: str = "data/Datasets/test/labels",
    eval_dir: str = "evaluation/classification",
    conf_threshold: float = 0.25,
    iou_match_threshold: float = 0.50,
    padding_ratios: List[float] = (0.0, 0.10, 0.15, 0.20, 0.25),
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = YOLO(str(REPO_ROOT / detector_weights))

    ckpt = torch.load(REPO_ROOT / classifier_weights, map_location=device, weights_only=False)
    backbone = ckpt.get("config", {}).get("model", {}).get("backbone", "efficientnet_b0")
    img_size = ckpt.get("config", {}).get("training", {}).get("image_size", 224)
    clf = DamageClassifier(backbone_name=backbone, num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    clf.load_state_dict(ckpt["model_state_dict"])
    clf.eval()
    tf = get_transforms(img_size=img_size, is_train=False)

    imgs_path = REPO_ROOT / images_dir
    lbls_path = REPO_ROOT / labels_dir
    label_files = sorted(lbls_path.glob("*.txt"))

    # Cache detector predictions & GT per image
    cached_items = []
    for lf in label_files:
        img_path = imgs_path / f"{lf.stem}.jpg"
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        with open(lf, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                gt_boxes.append({
                    "cls": cid,
                    "xyxy": np.array([(xc - 0.5 * bw) * w, (yc - 0.5 * bh) * h, (xc + 0.5 * bw) * w, (yc + 0.5 * bh) * h]),
                })

        res = det.predict(source=img, conf=conf_threshold, verbose=False)[0]
        preds = []
        for b in res.boxes:
            preds.append({
                "cls": int(b.cls[0].item()),
                "conf": float(b.conf[0].item()),
                "xyxy": b.xyxy[0].cpu().numpy().astype(float),
            })
        preds.sort(key=lambda d: d["conf"], reverse=True)
        cached_items.append({"img": img, "h": h, "w": w, "gt": gt_boxes, "preds": preds})

    # Class-agnostic geometric matching (to evaluate pure label classification on localized boxes)
    # Plus class-aware detection TP/FP/FN before vs after Stage 2 refinement
    sweep_results = {}
    for pad in padding_ratios:
        geom_true, geom_yolo, geom_effnet = [], [], []
        tp_s1, fp_s1, fn_s1 = 0, 0, 0
        tp_s2, fp_s2, fn_s2 = 0, 0, 0
        total_gt = 0
        total_preds = 0

        for item in cached_items:
            img, h, w = item["img"], item["h"], item["w"]
            gt_boxes = item["gt"]
            preds = item["preds"]
            total_gt += len(gt_boxes)
            total_preds += len(preds)

            # Classify every predicted box with Stage 2 at this padding
            refined_cls = []
            for p in preds:
                x1, y1, x2, y2 = p["xyxy"]
                bw, bh = x2 - x1, y2 - y1
                cx1 = max(0, int(x1 - bw * pad))
                cy1 = max(0, int(y1 - bh * pad))
                cx2 = min(w, int(x2 + bw * pad))
                cy2 = min(h, int(y2 + bh * pad))
                crop = img[cy1:cy2, cx1:cx2]
                if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                    refined_cls.append(p["cls"])
                    continue
                crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                crop_t = tf(crop_pil).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = clf.predict_proba(crop_t)[0].cpu().numpy()
                refined_cls.append(int(np.argmax(probs)))

            # 1) Geometric match (any class) to inspect classifier accuracy on localized crops
            used_gt_geom = set()
            for pi, p in enumerate(preds):
                best_iou, best_gi = 0.0, -1
                for gi, g in enumerate(gt_boxes):
                    if gi not in used_gt_geom:
                        iou = _iou_xyxy(p["xyxy"], g["xyxy"])
                        if iou > best_iou:
                            best_iou, best_gi = iou, gi
                if best_gi >= 0 and best_iou >= iou_match_threshold:
                    used_gt_geom.add(best_gi)
                    geom_true.append(gt_boxes[best_gi]["cls"])
                    geom_yolo.append(p["cls"])
                    geom_effnet.append(refined_cls[pi])

            # 2) Class-aware end-to-end F1: Stage 1 only vs Stage 1 + Stage 2
            used_s1 = set()
            for p in preds:
                best_iou, best_gi = 0.0, -1
                for gi, g in enumerate(gt_boxes):
                    if gi not in used_s1 and g["cls"] == p["cls"]:
                        iou = _iou_xyxy(p["xyxy"], g["xyxy"])
                        if iou > best_iou:
                            best_iou, best_gi = iou, gi
                if best_gi >= 0 and best_iou >= iou_match_threshold:
                    used_s1.add(best_gi)
                    tp_s1 += 1
                else:
                    fp_s1 += 1
            fn_s1 += len(gt_boxes) - len(used_s1)

            used_s2 = set()
            for pi, p in enumerate(preds):
                cls2 = refined_cls[pi]
                best_iou, best_gi = 0.0, -1
                for gi, g in enumerate(gt_boxes):
                    if gi not in used_s2 and g["cls"] == cls2:
                        iou = _iou_xyxy(p["xyxy"], g["xyxy"])
                        if iou > best_iou:
                            best_iou, best_gi = iou, gi
                if best_gi >= 0 and best_iou >= iou_match_threshold:
                    used_s2.add(best_gi)
                    tp_s2 += 1
                else:
                    fp_s2 += 1
            fn_s2 += len(gt_boxes) - len(used_s2)

        def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}

        sweep_results[f"pad_{int(pad*100)}pct"] = {
            "padding_ratio": pad,
            "total_images": len(cached_items),
            "total_gt_boxes": total_gt,
            "total_predicted_boxes": total_preds,
            "geometrically_matched_crops": len(geom_true),
            "unmatched_predicted_fp_crops": total_preds - len(geom_true),
            "missed_gt_boxes": total_gt - len(geom_true),
            "matched_crop_yolo_acc": round(float(accuracy_score(geom_true, geom_yolo)), 4) if geom_true else 0.0,
            "matched_crop_yolo_macro_f1": round(float(f1_score(geom_true, geom_yolo, average="macro", zero_division=0)), 4) if geom_true else 0.0,
            "matched_crop_effnet_acc": round(float(accuracy_score(geom_true, geom_effnet)), 4) if geom_true else 0.0,
            "matched_crop_effnet_macro_f1": round(float(f1_score(geom_true, geom_effnet, average="macro", zero_division=0)), 4) if geom_true else 0.0,
            "end_to_end_detector_only": _prf(tp_s1, fp_s1, fn_s1),
            "end_to_end_two_stage": _prf(tp_s2, fp_s2, fn_s2),
        }

    out_path = REPO_ROOT / eval_dir / "phase5_predicted_crop_eval_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2)

    print("=== Stage 2 Predicted-Crop & Padding Sweep (CarDD Test N=374) ===")
    for k, v in sweep_results.items():
        print(
            f"  {k:<10} | Matched={v['geometrically_matched_crops']}/{v['total_gt_boxes']} "
            f"| Crop Acc: YOLO={v['matched_crop_yolo_acc']:.4f} vs EffNet={v['matched_crop_effnet_acc']:.4f} "
            f"| E2E F1: S1={v['end_to_end_detector_only']['f1']:.4f} vs S2={v['end_to_end_two_stage']['f1']:.4f}"
        )
    print(f"Saved report to: {out_path}")
    return sweep_results


if __name__ == "__main__":
    evaluate_end_to_end_crops()
