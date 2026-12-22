"""Official COCOeval Box & Mask AP evaluator and clean-car negative benchmark."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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


COCO_METRIC_INDEX: Dict[str, int] = {
    "AP": 0,
    "AP50": 1,
    "AP75": 2,
    "AP_S": 3,
    "AP_M": 4,
    "AP_L": 5,
}


def _extract_coco_stats_dict(stats: Sequence[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, idx in COCO_METRIC_INDEX.items():
        val = float(stats[idx]) if idx < len(stats) else -1.0
        out[name] = val if val >= 0.0 else float("nan")
    return out


def _evaluate_resampled_eval_imgs(
    coco_eval: COCOeval,
    base_eval_imgs: List[Any],
    base_cat_count: int,
    base_area_count: int,
    base_img_count: int,
    sampled_img_indices: np.ndarray,
) -> Dict[str, float]:
    orig_eval_imgs = coco_eval.evalImgs
    orig_eval_img_ids = list(coco_eval._paramsEval.imgIds)
    orig_param_img_ids = list(coco_eval.params.imgIds)
    n_samp = int(len(sampled_img_indices))
    fake_ids = list(range(n_samp))

    resampled: List[Any] = []
    for k0 in range(base_cat_count):
        nk = k0 * base_area_count * base_img_count
        for a0 in range(base_area_count):
            na = a0 * base_img_count
            for idx in sampled_img_indices:
                resampled.append(base_eval_imgs[nk + na + int(idx)])

    try:
        coco_eval.evalImgs = resampled
        coco_eval._paramsEval.imgIds = fake_ids
        coco_eval.params.imgIds = fake_ids
        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval.accumulate()
            coco_eval.summarize()
        return _extract_coco_stats_dict(coco_eval.stats)
    finally:
        coco_eval.evalImgs = orig_eval_imgs
        coco_eval._paramsEval.imgIds = orig_eval_img_ids
        coco_eval.params.imgIds = orig_param_img_ids


def _prepare_coco_eval_object(
    gt_coco_json: Path,
    pred_coco_json: Path,
    iou_type: str = "bbox",
) -> Optional[COCOeval]:
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_coco_json))
        preds_raw = json.loads(Path(pred_coco_json).read_text(encoding="utf-8"))
        if not preds_raw:
            return None
        coco_dt = coco_gt.loadRes(preds_raw)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType=iou_type)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    return coco_eval


def bootstrap_coco_ap_ci(
    gt_coco_json: Path,
    pred_coco_json: Path,
    iou_type: str = "bbox",
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute image-level bootstrap 95% confidence intervals for COCO AP metrics."""
    coco_eval = _prepare_coco_eval_object(gt_coco_json, pred_coco_json, iou_type=iou_type)
    if coco_eval is None:
        return {
            name: {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "std": 0.0}
            for name in COCO_METRIC_INDEX
        }

    point_stats = _extract_coco_stats_dict(coco_eval.stats)
    pe = coco_eval._paramsEval
    base_eval_imgs = list(coco_eval.evalImgs)
    k0 = len(pe.catIds) if pe.useCats else 1
    a0 = len(pe.areaRng)
    i0 = len(pe.imgIds)

    rng = np.random.default_rng(seed)
    boot_samples: Dict[str, List[float]] = {name: [] for name in COCO_METRIC_INDEX}
    for _ in range(int(n_bootstrap)):
        sampled_idx = rng.integers(0, i0, size=i0)
        rep = _evaluate_resampled_eval_imgs(coco_eval, base_eval_imgs, k0, a0, i0, sampled_idx)
        for name, val in rep.items():
            if not np.isnan(val):
                boot_samples[name].append(val)

    summary: Dict[str, Any] = {}
    for name in COCO_METRIC_INDEX:
        pt = 0.0 if np.isnan(point_stats[name]) else float(point_stats[name])
        vals = np.asarray(boot_samples[name], dtype=np.float64)
        if vals.size == 0:
            summary[name] = {"point": pt, "ci95_low": pt, "ci95_high": pt, "std": 0.0}
        else:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            summary[name] = {
                "point": pt,
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            }
    return summary


def paired_bootstrap_coco_diff_ci(
    gt_coco_json: Path,
    baseline_pred_json: Path,
    candidate_pred_json: Path,
    iou_type: str = "bbox",
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired image-level bootstrap 95% CI for candidate minus baseline COCO AP."""
    base_eval = _prepare_coco_eval_object(gt_coco_json, baseline_pred_json, iou_type=iou_type)
    cand_eval = _prepare_coco_eval_object(gt_coco_json, candidate_pred_json, iou_type=iou_type)

    with contextlib.redirect_stdout(io.StringIO()):
        n_images = len(COCO(str(gt_coco_json)).getImgIds())

    if base_eval is None or cand_eval is None or n_images == 0:
        base_pt = _extract_coco_stats_dict(base_eval.stats) if base_eval else {k: 0.0 for k in COCO_METRIC_INDEX}
        cand_pt = _extract_coco_stats_dict(cand_eval.stats) if cand_eval else {k: 0.0 for k in COCO_METRIC_INDEX}
        out: Dict[str, Any] = {}
        for name in COCO_METRIC_INDEX:
            bv = 0.0 if np.isnan(base_pt[name]) else float(base_pt[name])
            cv = 0.0 if np.isnan(cand_pt[name]) else float(cand_pt[name])
            d = cv - bv
            out[name] = {"baseline": bv, "candidate": cv, "delta_point": d, "ci95_low": d, "ci95_high": d}
        return out

    base_pt = _extract_coco_stats_dict(base_eval.stats)
    cand_pt = _extract_coco_stats_dict(cand_eval.stats)
    b_pe = base_eval._paramsEval
    c_pe = cand_eval._paramsEval
    b_imgs, c_imgs = list(base_eval.evalImgs), list(cand_eval.evalImgs)
    b_k0, c_k0 = (len(b_pe.catIds) if b_pe.useCats else 1), (len(c_pe.catIds) if c_pe.useCats else 1)
    b_a0, c_a0 = len(b_pe.areaRng), len(c_pe.areaRng)
    i0 = len(b_pe.imgIds)

    rng = np.random.default_rng(seed)
    diffs: Dict[str, List[float]] = {name: [] for name in COCO_METRIC_INDEX}
    for _ in range(int(n_bootstrap)):
        sampled_idx = rng.integers(0, i0, size=i0)
        b_rep = _evaluate_resampled_eval_imgs(base_eval, b_imgs, b_k0, b_a0, i0, sampled_idx)
        c_rep = _evaluate_resampled_eval_imgs(cand_eval, c_imgs, c_k0, c_a0, i0, sampled_idx)
        for name in COCO_METRIC_INDEX:
            if not np.isnan(b_rep[name]) and not np.isnan(c_rep[name]):
                diffs[name].append(float(c_rep[name] - b_rep[name]))

    summary: Dict[str, Any] = {}
    for name in COCO_METRIC_INDEX:
        bv = 0.0 if np.isnan(base_pt[name]) else float(base_pt[name])
        cv = 0.0 if np.isnan(cand_pt[name]) else float(cand_pt[name])
        dp = cv - bv
        vals = np.asarray(diffs[name], dtype=np.float64)
        if vals.size == 0:
            summary[name] = {"baseline": bv, "candidate": cv, "delta_point": dp, "ci95_low": dp, "ci95_high": dp}
        else:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            summary[name] = {
                "baseline": bv,
                "candidate": cv,
                "delta_point": dp,
                "ci95_low": float(lo),
                "ci95_high": float(hi),
            }
    return summary
