"""Phase 12 — Multi-Stage Error Analysis & Failure Mode Taxonomy.

Computes empirical failure diagnostics directly from saved predictions,
ground-truth CarDD test labels (N=374), classification/component/severity
reports, and Copart test residuals (N=2,878). Zero hardcoded diagnostic rates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    xa = max(float(a[0]), float(b[0]))
    ya = max(float(a[1]), float(b[1]))
    xb = min(float(a[2]), float(b[2]))
    yb = min(float(a[3]), float(b[3]))
    iw = max(0.0, xb - xa)
    ih = max(0.0, yb - ya)
    inter = iw * ih
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def analyze_stage1_cardd_test(
    weights_path: Path,
    images_dir: Path,
    labels_dir: Path,
    conf_thresh: float = 0.25,
    iou_match_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Audit YOLOv8n predictions vs CarDD test GT boxes directly by scale & aspect ratio."""
    model = YOLO(str(weights_path))
    label_files = sorted(labels_dir.glob("*.txt"))

    total_gt = 0
    total_tp = 0
    total_fp = 0

    small_gt, small_tp = 0, 0      # area < 32x32 px
    medium_gt, medium_tp = 0, 0    # 32^2 <= area < 96^2 px
    large_gt, large_tp = 0, 0      # area >= 96^2 px
    extreme_ar_gt, extreme_ar_tp = 0, 0  # max(w/h, h/w) > 4.0

    for lf in label_files:
        img_path = images_dir / f"{lf.stem}.jpg"
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes: List[Dict[str, Any]] = []
        with open(lf, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - 0.5 * bw) * w
                y1 = (yc - 0.5 * bh) * h
                x2 = (xc + 0.5 * bw) * w
                y2 = (yc + 0.5 * bh) * h
                px_area = max(0.0, (x2 - x1) * (y2 - y1))
                px_w = max(1e-3, x2 - x1)
                px_h = max(1e-3, y2 - y1)
                ar = max(px_w / px_h, px_h / px_w)
                gt_boxes.append({
                    "cls": cls_id,
                    "xyxy": np.array([x1, y1, x2, y2], dtype=float),
                    "area": px_area,
                    "ar": ar,
                    "matched": False,
                })

        res = model.predict(source=img, conf=conf_thresh, verbose=False)[0]
        preds = []
        for b in res.boxes:
            preds.append({
                "cls": int(b.cls[0].item()),
                "conf": float(b.conf[0].item()),
                "xyxy": b.xyxy[0].cpu().numpy().astype(float),
            })
        preds.sort(key=lambda d: d["conf"], reverse=True)

        for p in preds:
            best_iou = 0.0
            best_idx = -1
            for gi, g in enumerate(gt_boxes):
                if not g["matched"] and g["cls"] == p["cls"]:
                    iou = _box_iou_xyxy(p["xyxy"], g["xyxy"])
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = gi
            if best_idx >= 0 and best_iou >= iou_match_thresh:
                gt_boxes[best_idx]["matched"] = True
                total_tp += 1
            else:
                total_fp += 1

        for g in gt_boxes:
            total_gt += 1
            hit = 1 if g["matched"] else 0
            if g["area"] < 32 * 32:
                small_gt += 1
                small_tp += hit
            elif g["area"] < 96 * 96:
                medium_gt += 1
                medium_tp += hit
            else:
                large_gt += 1
                large_tp += hit
            if g["ar"] > 4.0:
                extreme_ar_gt += 1
                extreme_ar_tp += hit

    recall_all = total_tp / total_gt if total_gt else 0.0
    fp_rate = total_fp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    return {
        "images_evaluated": len(label_files),
        "total_gt_boxes": total_gt,
        "conf_threshold": conf_thresh,
        "iou_match_threshold": iou_match_thresh,
        "overall_recall_at_conf": round(recall_all, 4),
        "miss_rate_at_conf_pct": round((1.0 - recall_all) * 100.0, 2),
        "false_positive_share_pct": round(fp_rate * 100.0, 2),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "scale_recall": {
            "small_lt_32sq": {"support": small_gt, "matched": small_tp, "recall": round(small_tp / small_gt, 4) if small_gt else None},
            "medium_32sq_to_96sq": {"support": medium_gt, "matched": medium_tp, "recall": round(medium_tp / medium_gt, 4) if medium_gt else None},
            "large_ge_96sq": {"support": large_gt, "matched": large_tp, "recall": round(large_tp / large_gt, 4) if large_gt else None},
        },
        "extreme_aspect_ratio_gt_4": {
            "support": extreme_ar_gt,
            "matched": extreme_ar_tp,
            "recall": round(extreme_ar_tp / extreme_ar_gt, 4) if extreme_ar_gt else None,
        },
    }


def run_error_analysis(
    data_dir: str = "data/processed",
    models_dir: str = "models/cost",
    output_dir: str = "evaluation/error_analysis",
) -> Dict[str, Any]:
    """Execute complete empirical multi-stage error audit and export diagnostics."""
    data_path = REPO_ROOT / data_dir
    models_path = REPO_ROOT / models_dir
    out_path = REPO_ROOT / output_dir
    out_path.mkdir(parents=True, exist_ok=True)

    print("=== Phase 12: Executing Empirical Multi-Stage Error Analysis ===")

    # 1. Stage 1 Detection Error Audit on CarDD test
    det_weights = REPO_ROOT / "models" / "detection" / "phase4_yolov8n_baseline" / "weights" / "best.pt"
    cardd_imgs = REPO_ROOT / "data" / "Datasets" / "test" / "images"
    cardd_lbls = REPO_ROOT / "data" / "Datasets" / "test" / "labels"
    stage1_audit = analyze_stage1_cardd_test(det_weights, cardd_imgs, cardd_lbls)

    p4_report_path = REPO_ROOT / "evaluation" / "detection" / "phase4_test_report.json"
    p4_report = json.loads(p4_report_path.read_text(encoding="utf-8")) if p4_report_path.exists() else {}
    stage1_map50 = float(p4_report.get("overall_metrics", {}).get("mAP50", 0.0))

    # 2. Stage 2 Crop Classification Audit from phase5_test_report.json
    p5_path = REPO_ROOT / "evaluation" / "classification" / "phase5_test_report.json"
    p5 = json.loads(p5_path.read_text(encoding="utf-8"))
    cm2 = np.array(p5["confusion_matrix"], dtype=int)
    total_crops = int(cm2.sum())
    total_err2 = int(total_crops - np.trace(cm2))
    dent_scratch_swaps = int(cm2[0, 1] + cm2[1, 0])
    crack_scratch_swaps = int(cm2[1, 2] + cm2[2, 1])

    # 3. Stage 3 Component Assignment Audit from component_validation_results.json
    comp_path = REPO_ROOT / "evaluation" / "component" / "component_validation_results.json"
    comp_rep = json.loads(comp_path.read_text(encoding="utf-8"))
    cm3 = np.array(comp_rep["confusion_matrix"], dtype=int)
    comp_classes = comp_rep["present_classes"]
    cidx = {c: i for i, c in enumerate(comp_classes)}
    total_comp = int(cm3.sum())
    total_err3 = int(total_comp - np.trace(cm3))
    bumper_swaps = int(cm3[cidx["front_bumper"], cidx["rear_bumper"]] + cm3[cidx["rear_bumper"], cidx["front_bumper"]])
    fender_bumper_swaps = int(cm3[cidx["fender"], cidx["front_bumper"]] + cm3[cidx["front_bumper"], cidx["fender"]])
    door_bumper_swaps = int(
        cm3[cidx["door"], cidx["front_bumper"]]
        + cm3[cidx["front_bumper"], cidx["door"]]
        + cm3[cidx["door"], cidx["rear_bumper"]]
        + cm3[cidx["rear_bumper"], cidx["door"]]
    )

    # 4. Stage 4 Severity Audit from phase7_baseline_ce / phase7_severity_report_test.json
    sev_base_path = REPO_ROOT / "evaluation" / "severity" / "phase7_baseline_ce_severity_report_test.json"
    if not sev_base_path.exists():
        sev_base_path = REPO_ROOT / "evaluation" / "severity" / "phase7_severity_report_test.json"
    sev_rep = json.loads(sev_base_path.read_text(encoding="utf-8"))
    cm4 = np.array(sev_rep["confusion_matrix"], dtype=int)
    total_sev = int(cm4.sum())
    total_err4 = int(total_sev - np.trace(cm4))
    mod_sev_swaps = int(cm4[1, 2] + cm4[2, 1])
    min_mod_swaps = int(cm4[0, 1] + cm4[1, 0])
    extreme_sev_swaps = int(cm4[0, 2] + cm4[2, 0])

    # 5. Stage 5 Cost Model Error Audit (Test Split Residuals)
    X_test = np.load(data_path / "cost_X_test.npy")
    y_test_raw = np.load(data_path / "cost_y_test_raw.npy")
    best_model = joblib.load(models_path / "best_cost_model.joblib")
    pred_test_raw = np.maximum(0.0, np.expm1(best_model.predict(X_test)))

    abs_errors = np.abs(y_test_raw - pred_test_raw)
    pct_errors = abs_errors / np.maximum(y_test_raw, 1.0) * 100.0
    residuals = y_test_raw - pred_test_raw

    outlier_thresh = np.percentile(abs_errors, 95)
    outlier_mask = abs_errors >= outlier_thresh
    test_df = pd.read_csv(data_path / "cost_features_test.csv")
    outlier_df = test_df[outlier_mask].copy()
    outlier_df["abs_error"] = abs_errors[outlier_mask]
    outlier_df["predicted_cost"] = pred_test_raw[outlier_mask]
    outlier_df["residual"] = residuals[outlier_mask]

    underpredict_count = int(np.sum(outlier_df["residual"] > 0))
    overpredict_count = int(np.sum(outlier_df["residual"] < 0))
    gt50_rel_err_pct = round(float(np.mean(pct_errors > 50.0) * 100.0), 2)

    taxonomy = {
        "stage_1_yolo_detection": {
            "component": "YOLOv8n Object Detector (CarDD Test N=374)",
            "reported_mAP50": round(stage1_map50, 4),
            "empirical_audit": stage1_audit,
        },
        "stage_2_damage_classification": {
            "component": "EfficientNet-B0 Crop Classifier (GT Crops N=784)",
            "accuracy": p5["overall_metrics"]["accuracy"],
            "error_rate_pct": round(total_err2 / total_crops * 100.0, 2),
            "total_errors": total_err2,
            "dent_scratch_swaps": dent_scratch_swaps,
            "dent_scratch_share_of_errors_pct": round(dent_scratch_swaps / total_err2 * 100.0, 2) if total_err2 else 0.0,
            "crack_scratch_swaps": crack_scratch_swaps,
            "crack_scratch_share_of_errors_pct": round(crack_scratch_swaps / total_err2 * 100.0, 2) if total_err2 else 0.0,
        },
        "stage_3_component_identification": {
            "component": "10-Panel Ontology & HSV Taillight Cue (N=150)",
            "accuracy": comp_rep["overall_accuracy"],
            "error_rate_pct": round(total_err3 / total_comp * 100.0, 2),
            "total_errors": total_err3,
            "front_rear_bumper_swaps": bumper_swaps,
            "front_rear_bumper_share_of_errors_pct": round(bumper_swaps / total_err3 * 100.0, 2) if total_err3 else 0.0,
            "door_bumper_swaps": door_bumper_swaps,
            "fender_front_bumper_swaps": fender_bumper_swaps,
        },
        "stage_4_severity_assessment": {
            "component": f"ResNet18 Severity ({sev_rep.get('loss_type', 'ce')}, data3a Test N={total_sev})",
            "accuracy": sev_rep["overall_metrics"]["accuracy"],
            "error_rate_pct": round(total_err4 / total_sev * 100.0, 2),
            "total_errors": total_err4,
            "moderate_severe_swaps": mod_sev_swaps,
            "moderate_severe_share_of_errors_pct": round(mod_sev_swaps / total_err4 * 100.0, 2) if total_err4 else 0.0,
            "minor_moderate_swaps": min_mod_swaps,
            "minor_severe_extreme_swaps": extreme_sev_swaps,
        },
        "stage_5_repair_cost_regressor": {
            "component": f"{type(best_model).__name__} (Copart Test N={len(y_test_raw)})",
            "diagnostics": {
                "total_test_samples": int(len(y_test_raw)),
                "mean_absolute_error_dollar": round(float(np.mean(abs_errors)), 2),
                "median_absolute_error_dollar": round(float(np.median(abs_errors)), 2),
                "gt_50pct_relative_error_rate_pct": gt50_rel_err_pct,
                "p95_error_threshold_dollar": round(float(outlier_thresh), 2),
                "severe_underprediction_count": underpredict_count,
                "severe_overprediction_count": overpredict_count,
            },
        },
    }

    report_file = out_path / "phase12_error_taxonomy.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(taxonomy, f, indent=2)
    print(f"Saved empirical error taxonomy report to: {report_file}")

    # Plots using purely measured values
    sns.set_theme(style="whitegrid", font_scale=1.1)

    plt.figure(figsize=(10, 6))
    plt.scatter(test_df["vehicle_age"], abs_errors, alpha=0.35, color="#2b5c8f", s=20)
    age_bins = np.arange(0, 30, 2)
    bin_centers = 0.5 * (age_bins[:-1] + age_bins[1:])
    median_errs = [
        np.median(abs_errors[(test_df["vehicle_age"] >= b1) & (test_df["vehicle_age"] < b2)])
        if np.sum((test_df["vehicle_age"] >= b1) & (test_df["vehicle_age"] < b2)) > 10
        else np.nan
        for b1, b2 in zip(age_bins[:-1], age_bins[1:])
    ]
    plt.plot(bin_centers, median_errs, "r-o", linewidth=2.5, label="Median Absolute Error Trend")
    plt.title("Repair Cost Estimation Absolute Error ($) vs Vehicle Age")
    plt.xlabel("Vehicle Age (Years)")
    plt.ylabel("Absolute Prediction Error ($ USD)")
    plt.ylim(0, 25000)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path / "cost_error_by_vehicle_age.png", dpi=300)
    plt.close()

    stages = [
        "Stage 1:\nYOLO Miss Rate\n(CarDD Test)",
        "Stage 2:\nGT-Crop Error\n(EffNet-B0)",
        "Stage 3:\nComponent Error\n(N=150 Boxes)",
        "Stage 4:\nSeverity Error\n(data3a Test)",
        "Stage 5:\nCost >50% Err\n(Copart Test)",
    ]
    error_rates = [
        stage1_audit["miss_rate_at_conf_pct"],
        taxonomy["stage_2_damage_classification"]["error_rate_pct"],
        taxonomy["stage_3_component_identification"]["error_rate_pct"],
        taxonomy["stage_4_severity_assessment"]["error_rate_pct"],
        gt50_rel_err_pct,
    ]

    plt.figure(figsize=(11, 5.5))
    bars = plt.bar(stages, error_rates, color=["#e74c3c", "#3498db", "#f39c12", "#9b59b6", "#1abc9c"], width=0.55)
    plt.title("Measured Error / Miss Rate (%) by Pipeline Stage")
    plt.ylabel("Rate (%)")
    plt.ylim(0, max(error_rates) * 1.25)
    for bar in bars:
        h = bar.get_height()
        plt.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h + 0.8), ha="center", weight="bold")
    plt.tight_layout()
    plt.savefig(out_path / "error_distribution_by_stage.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=outlier_df,
        x="brand_tier",
        y="residual",
        hue="brand_tier",
        order=["standard", "premium", "luxury"],
        palette="vlag",
        legend=False,
        showfliers=False,
    )
    plt.axhline(0, color="black", linestyle="--", alpha=0.7)
    plt.title("Outlier Claim Residuals by Brand Tier (Top 5% Error Cases)")
    plt.xlabel("Brand Tier")
    plt.ylabel("Residual ($ USD: Actual - Predicted)")
    plt.tight_layout()
    plt.savefig(out_path / "outlier_residuals_by_tier.png", dpi=300)
    plt.close()

    print("Phase 12 Empirical Error Analysis complete.")
    return taxonomy


if __name__ == "__main__":
    run_error_analysis()
