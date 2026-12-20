"""Official COCOeval Box & Mask AP evaluator and clean-car negative benchmark."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _zero_coco_metrics(categories: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "AP": 0.0,
        "AP50": 0.0,
        "AP75": 0.0,
        "AP_S": 0.0,
        "AP_M": 0.0,
        "AP_L": 0.0,
        "per_class_AP": {str(c["name"]): 0.0 for c in categories},
        "per_class_AP50": {str(c["name"]): 0.0 for c in categories},
    }


def evaluate_coco_predictions(
    gt_coco_json: Path,
    pred_coco_json: Path,
    iou_type: str = "bbox",
) -> Dict[str, Any]:
    """Compute official COCO Box or Mask AP metrics with per-class breakdown."""
    gt_path = Path(gt_coco_json)
    pred_path = Path(pred_coco_json)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        preds_raw = json.loads(pred_path.read_text(encoding="utf-8"))

    categories = coco_gt.loadCats(coco_gt.getCatIds())
    if not preds_raw:
        return _zero_coco_metrics(categories)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(preds_raw)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType=iou_type)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    precision = coco_eval.eval["precision"]  # [T, R, K, A=all/s/m/l, M=maxDets]
    per_class_ap: Dict[str, float] = {}
    per_class_ap50: Dict[str, float] = {}

    for k, cat in enumerate(categories):
        name = str(cat["name"])
        cls_slice = precision[:, :, k, 0, -1]
        valid = cls_slice[cls_slice > -1]
        per_class_ap[name] = float(np.mean(valid)) if valid.size > 0 else float("nan")

        cls_50 = precision[0, :, k, 0, -1]
        valid_50 = cls_50[cls_50 > -1]
        per_class_ap50[name] = float(np.mean(valid_50)) if valid_50.size > 0 else float("nan")

    def _safe_stat(idx: int) -> float:
        val = float(stats[idx])
        return val if val >= 0.0 else 0.0

    return {
        "iou_type": iou_type,
        "AP": _safe_stat(0),
        "AP50": _safe_stat(1),
        "AP75": _safe_stat(2),
        "AP_S": _safe_stat(3),
        "AP_M": _safe_stat(4),
        "AP_L": _safe_stat(5),
        "per_class_AP": per_class_ap,
        "per_class_AP50": per_class_ap50,
    }


def evaluate_clean_car_negatives(
    clean_images_dir: Path,
    pred_counts_by_filename: Dict[str, int],
) -> Dict[str, Any]:
    """Measure clean-car specificity and false-positives-per-image on undamaged cars."""
    root = Path(clean_images_dir)
    img_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    total = len(img_files)
    if total == 0:
        return {
            "total_clean_images": 0,
            "clean_images_with_zero_fp": 0,
            "specificity": 0.0,
            "total_false_positives": 0,
            "false_positives_per_image": 0.0,
        }

    zero_fp = 0
    total_fp = 0
    for img_path in img_files:
        cnt = int(
            pred_counts_by_filename.get(
                img_path.name, pred_counts_by_filename.get(str(img_path), 0)
            )
        )
        if cnt == 0:
            zero_fp += 1
        total_fp += cnt

    return {
        "total_clean_images": total,
        "clean_images_with_zero_fp": zero_fp,
        "specificity": float(zero_fp / total),
        "total_false_positives": total_fp,
        "false_positives_per_image": float(total_fp / total),
    }
