"""Step 2 — CarDD Per-Class Deficit & Reflection/Omission Failure Audit."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.train_fp_verifier import compute_box_iou

DCN_PLUS_R101_TABLE_V: Dict[str, Dict[str, float]] = {
    "dent": {"mask_ap": 0.4050, "box_ap": 0.4220},
    "scratch": {"mask_ap": 0.3430, "box_ap": 0.4230},
    "crack": {"mask_ap": 0.1660, "box_ap": 0.2960},
    "glass shatter": {"mask_ap": 0.8960, "box_ap": 0.9010},
    "lamp broken": {"mask_ap": 0.7080, "box_ap": 0.6950},
    "tire flat": {"mask_ap": 0.9000, "box_ap": 0.9020},
}


def _xywh_to_xyxy(bbox: List[float]) -> List[float]:
    x, y, w, h = [float(v) for v in bbox]
    return [x, y, x + max(w, 0.0), y + max(h, 0.0)]


def _size_bucket_cardd(area: float) -> str:
    # Note: CarDD paper Section V-B defines small < 128^2, medium [128^2, 256^2], large > 256^2
    if area < 128.0 * 128.0:
        return "cardd_small(<128^2)"
    if area <= 256.0 * 256.0:
        return "cardd_medium(128^2-256^2)"
    return "cardd_large(>256^2)"


def audit_cardd_predictions(
    gt_json: Path,
    pred_json: Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    summary_json: Path | None = None,
    model_key: str = "yolo26s_seg_p2v2_1024",
    max_examples: int = 30,
) -> Dict[str, Any]:
    """Audit CarDD FN/FP failures, wrong-class swaps, and exact DCN+ Table V AP deltas."""
    gt = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    preds_raw = json.loads(Path(pred_json).read_text(encoding="utf-8"))

    img_meta = {int(img["id"]): img for img in gt.get("images", [])}
    cat_map = {int(c["id"]): str(c["name"]) for c in gt.get("categories", [])}

    gt_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in gt.get("annotations", []):
        gt_by_img[int(ann["image_id"])].append(
            {
                "ann_id": int(ann["id"]),
                "cat_id": int(ann["category_id"]),
                "cat_name": cat_map.get(int(ann["category_id"]), str(ann["category_id"])),
                "bbox_xywh": [float(v) for v in ann["bbox"]],
                "xyxy": _xywh_to_xyxy(ann["bbox"]),
                "area": float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])),
                "matched": False,
            }
        )

    pred_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for pred in preds_raw:
        sc = float(pred.get("score", 0.0))
        if sc < conf_threshold:
            continue
        pred_by_img[int(pred["image_id"])].append(
            {
                "cat_id": int(pred["category_id"]),
                "cat_name": cat_map.get(int(pred["category_id"]), str(pred["category_id"])),
                "bbox_xywh": [float(v) for v in pred["bbox"]],
                "xyxy": _xywh_to_xyxy(pred["bbox"]),
                "score": sc,
                "matched": False,
            }
        )

    stats = {cname: {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "wrong_class_fn": 0, "cardd_small_gt": 0, "cardd_small_tp": 0} for cname in cat_map.values()}
    missed_examples: List[Dict[str, Any]] = []
    high_conf_fp_examples: List[Dict[str, Any]] = []

    for img_id, im in img_meta.items():
        fname = str(im["file_name"])
        gts = gt_by_img.get(img_id, [])
        preds = sorted(pred_by_img.get(img_id, []), key=lambda p: p["score"], reverse=True)

        # Match same-class TPs greedily
        for pred in preds:
            best_iou = 0.0
            best_idx = -1
            for gi, g in enumerate(gts):
                if g["matched"] or g["cat_id"] != pred["cat_id"]:
                    continue
                iou = compute_box_iou(pred["xyxy"], g["xyxy"])
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0:
                gts[best_idx]["matched"] = True
                pred["matched"] = True
                stats[pred["cat_name"]]["tp"] += 1
            else:
                stats[pred["cat_name"]]["fp"] += 1

        # Record missed GT + possible wrong-class swap
        for g in gts:
            cname = g["cat_name"]
            stats[cname]["gt"] += 1
            is_small = g["area"] < 128.0 * 128.0
            if is_small:
                stats[cname]["cardd_small_gt"] += 1
            if g["matched"]:
                if is_small:
                    stats[cname]["cardd_small_tp"] += 1
                continue

            stats[cname]["fn"] += 1
            wrong_cls = None
            wrong_iou = 0.0
            wrong_score = 0.0
            for pred in preds:
                if pred["cat_id"] == g["cat_id"]:
                    continue
                iou = compute_box_iou(pred["xyxy"], g["xyxy"])
                if iou >= iou_threshold and iou > wrong_iou:
                    wrong_iou = iou
                    wrong_cls = pred["cat_name"]
                    wrong_score = pred["score"]
            if wrong_cls is not None:
                stats[cname]["wrong_class_fn"] += 1

            w, h = max(float(g["bbox_xywh"][2]), 1e-3), max(float(g["bbox_xywh"][3]), 1e-3)
            missed_examples.append(
                {
                    "file_name": fname,
                    "class": cname,
                    "bbox_xywh": [round(v, 1) for v in g["bbox_xywh"]],
                    "area_px2": round(g["area"], 1),
                    "size_bucket_cardd": _size_bucket_cardd(g["area"]),
                    "aspect_ratio": round(max(w / h, h / w), 2),
                    "same_box_wrong_class_candidate": wrong_cls,
                    "wrong_class_iou": round(wrong_iou, 3) if wrong_cls else None,
                    "wrong_class_score": round(wrong_score, 3) if wrong_cls else None,
                }
            )

        # Record unmatched predictions sorted by score (candidate reflections vs unannotated damage)
        for pred in preds:
            if pred["matched"]:
                continue
            # Check max IoU against any GT box (any class)
            max_any_iou = max((compute_box_iou(pred["xyxy"], g["xyxy"]) for g in gts), default=0.0)
            high_conf_fp_examples.append(
                {
                    "file_name": fname,
                    "pred_class": pred["cat_name"],
                    "score": round(pred["score"], 4),
                    "bbox_xywh": [round(v, 1) for v in pred["bbox_xywh"]],
                    "max_iou_any_gt": round(max_any_iou, 3),
                    "candidate_cause": "borderline_or_class_swap" if max_any_iou >= 0.25 else "reflection_or_unannotated_gt",
                }
            )

    per_class_summary: Dict[str, Any] = {}
    for cname, s in stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        small_rec = float(s["cardd_small_tp"] / s["cardd_small_gt"]) if s["cardd_small_gt"] > 0 else 0.0
        per_class_summary[cname] = {
            **s,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "cardd_small_recall": round(small_rec, 4),
        }

    ap_deficit_verification: Dict[str, Any] = {}
    if summary_json is not None and Path(summary_json).exists():
        sum_data = json.loads(Path(summary_json).read_text(encoding="utf-8"))
        m_entry = sum_data.get("single_models", {}).get(model_key, {})
        box_pc = (m_entry.get("bbox") or {}).get("per_class_AP", {})
        seg_pc = (m_entry.get("segm") or {}).get("per_class_AP", {})
        for cname, base_vals in DCN_PLUS_R101_TABLE_V.items():
            b_val = box_pc.get(cname)
            s_val = seg_pc.get(cname)
            ap_deficit_verification[cname] = {
                "ours_box_ap": round(float(b_val), 4) if b_val is not None else None,
                "dcn_plus_r101_box_ap": base_vals["box_ap"],
                "delta_box_ap_pp": round((float(b_val) - base_vals["box_ap"]) * 100.0, 2) if b_val is not None else None,
                "ours_mask_ap": round(float(s_val), 4) if s_val is not None else None,
                "dcn_plus_r101_mask_ap": base_vals["mask_ap"],
                "delta_mask_ap_pp": round((float(s_val) - base_vals["mask_ap"]) * 100.0, 2) if s_val is not None else None,
            }

    high_conf_fp_examples.sort(key=lambda r: r["score"], reverse=True)
    missed_examples.sort(key=lambda r: (0 if r["same_box_wrong_class_candidate"] else 1, -r["area_px2"]))

    return {
        "conf_threshold": float(conf_threshold),
        "iou_threshold": float(iou_threshold),
        "ap_metric_column_note": "CarDD Table V reports COCO AP@[0.50:0.95] (NOT AP50), and Section V-B defines AP_S for area < 128^2 whereas pycocotools uses 32^2.",
        "ap_deficit_vs_dcn_plus_r101": ap_deficit_verification,
        "per_class_summary": per_class_summary,
        "missed_gt_examples": missed_examples[:max_examples],
        "high_conf_fp_examples": high_conf_fp_examples[:max_examples],
        "review_procedure": [
            "1. Verify per-class Box AP and Mask AP columns separately against Wang et al. (2023) Table V.",
            "2. Separate wrong-class boundary swaps (IoU >= 0.50 different label) from pure missed GT defects.",
            "3. Visually inspect highest-confidence unmatched predictions (max_iou_any_gt < 0.25) to distinguish metallic reflections from apparent unannotated ground-truth defects.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit CarDD test predictions for dent/scratch deficits & FP/FN.")
    parser.add_argument("--gt", type=Path, default=REPO_ROOT / "evaluation/phase_b_reports/local_cardd_test_bbox_gt.json")
    parser.add_argument("--preds", type=Path, default=REPO_ROOT / "evaluation/phase_b_reports/yolo26s_seg_p2v2_1024_test_preds.json")
    parser.add_argument("--summary", type=Path, default=REPO_ROOT / "evaluation/phase_b_reports/cardd_detection_summary.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "evaluation/phase_b_reports/cardd_dent_scratch_audit.json")
    args = parser.parse_args()

    res = audit_cardd_predictions(args.gt, args.preds, summary_json=args.summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({
        "ap_deficit_vs_dcn_plus_r101": res["ap_deficit_vs_dcn_plus_r101"],
        "per_class_summary": res["per_class_summary"],
        "top_5_high_conf_fp": res["high_conf_fp_examples"][:5],
        "top_5_missed_gt": res["missed_gt_examples"][:5],
    }, indent=2))


if __name__ == "__main__":
    main()
