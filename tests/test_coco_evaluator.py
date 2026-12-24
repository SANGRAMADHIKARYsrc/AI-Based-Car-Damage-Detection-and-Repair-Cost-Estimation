"""TDD tests for official COCO Box & Mask evaluator and clean-car negative benchmark."""

import json
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.evaluate_coco_ap import (
    bootstrap_coco_ap_ci,
    evaluate_clean_car_negatives,
    evaluate_coco_predictions,
    paired_bootstrap_coco_diff_ci,
)


def test_coco_box_and_mask_ap_perfect_predictions(tmp_path: Path):
    # Single-image COCO GT with polygon mask & bounding box
    gt = {
        "images": [{"id": 1, "file_name": "img1.jpg", "width": 200, "height": 200}],
        "categories": [
            {"id": 1, "name": "dent"},
            {"id": 2, "name": "scratch"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [40.0, 40.0, 80.0, 80.0],
                "area": 6400.0,
                "segmentation": [[40.0, 40.0, 120.0, 40.0, 120.0, 120.0, 40.0, 120.0]],
                "iscrowd": 0,
            }
        ],
    }
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    # Perfect prediction using RLE/polygon -> pycocotools compatible
    from pycocotools import mask as mask_util

    rle = mask_util.frPyObjects(gt["annotations"][0]["segmentation"], 200, 200)
    rle = mask_util.merge(rle)
    rle["counts"] = rle["counts"].decode("utf-8")

    preds = [
        {
            "image_id": 1,
            "category_id": 1,
            "bbox": [40.0, 40.0, 80.0, 80.0],
            "segmentation": rle,
            "score": 0.98,
        }
    ]
    pred_path = tmp_path / "preds.json"
    pred_path.write_text(json.dumps(preds), encoding="utf-8")

    box_res = evaluate_coco_predictions(gt_path, pred_path, iou_type="bbox")
    seg_res = evaluate_coco_predictions(gt_path, pred_path, iou_type="segm")

    assert box_res["AP"] >= 0.99
    assert box_res["AP50"] >= 0.99
    assert seg_res["AP"] >= 0.99
    assert seg_res["AP50"] >= 0.99
    assert "per_class_AP" in box_res
    assert box_res["per_class_AP"]["dent"] >= 0.99


def test_clean_car_negative_benchmark(tmp_path: Path):
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (128, 128), color=(80, 80, 80)).save(clean_dir / f"clean_{i}.jpg")

    # Mock prediction count map: 3 images with 0 boxes, 1 image with 2 false positives
    pred_counts = {"clean_0.jpg": 0, "clean_1.jpg": 0, "clean_2.jpg": 0, "clean_3.jpg": 2}
    res = evaluate_clean_car_negatives(clean_dir, pred_counts)
    assert res["total_clean_images"] == 4
    assert res["clean_images_with_zero_fp"] == 3
    assert res["specificity"] == 0.75
    assert res["false_positives_per_image"] == 0.5


def test_bootstrap_and_paired_coco_ap_ci(tmp_path: Path):
    gt = {
        "images": [
            {"id": 1, "file_name": "i1.jpg", "width": 200, "height": 200},
            {"id": 2, "file_name": "i2.jpg", "width": 200, "height": 200},
            {"id": 3, "file_name": "i3.jpg", "width": 200, "height": 200},
        ],
        "categories": [{"id": 1, "name": "dent"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [20.0, 20.0, 60.0, 60.0], "area": 3600.0, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [30.0, 30.0, 70.0, 70.0], "area": 4900.0, "iscrowd": 0},
            {"id": 3, "image_id": 3, "category_id": 1, "bbox": [40.0, 40.0, 80.0, 80.0], "area": 6400.0, "iscrowd": 0},
        ],
    }
    gt_path = tmp_path / "gt3.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    # Strong model hits all 3 boxes cleanly; weak model hits only 1 box
    strong_preds = [
        {"image_id": 1, "category_id": 1, "bbox": [20.0, 20.0, 60.0, 60.0], "score": 0.95},
        {"image_id": 2, "category_id": 1, "bbox": [30.0, 30.0, 70.0, 70.0], "score": 0.92},
        {"image_id": 3, "category_id": 1, "bbox": [40.0, 40.0, 80.0, 80.0], "score": 0.90},
    ]
    weak_preds = [
        {"image_id": 1, "category_id": 1, "bbox": [20.0, 20.0, 60.0, 60.0], "score": 0.90},
    ]
    strong_path = tmp_path / "strong.json"
    weak_path = tmp_path / "weak.json"
    strong_path.write_text(json.dumps(strong_preds), encoding="utf-8")
    weak_path.write_text(json.dumps(weak_preds), encoding="utf-8")

    ci_res = bootstrap_coco_ap_ci(gt_path, weak_path, iou_type="bbox", n_bootstrap=40, seed=42)
    assert 0.0 <= ci_res["AP"]["ci95_low"] <= ci_res["AP"]["point"] <= ci_res["AP"]["ci95_high"] <= 1.0
    assert 0.0 <= ci_res["AP50"]["ci95_low"] <= ci_res["AP50"]["point"] <= ci_res["AP50"]["ci95_high"] <= 1.0

    diff_res = paired_bootstrap_coco_diff_ci(
        gt_path, baseline_pred_json=weak_path, candidate_pred_json=strong_path, iou_type="bbox", n_bootstrap=40, seed=42
    )
    assert diff_res["AP"]["delta_point"] > 0.0
    assert diff_res["AP50"]["delta_point"] > 0.0
    assert diff_res["AP"]["ci95_low"] >= 0.0


def test_combined_damaged_and_clean_car_benchmark(tmp_path: Path):
    from src.detection.evaluate_coco_ap import evaluate_combined_damaged_and_clean

    gt = {
        "images": [
            {"id": 1, "file_name": "dmg_1.jpg", "width": 200, "height": 200},
        ],
        "categories": [
            {"id": 1, "name": "dent"},
            {"id": 2, "name": "scratch"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [20.0, 20.0, 80.0, 80.0], "area": 6400.0, "iscrowd": 0},
        ],
    }
    gt_path = tmp_path / "dmg_gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    dmg_preds = [{"image_id": 1, "category_id": 1, "bbox": [20.0, 20.0, 80.0, 80.0], "score": 0.90}]
    dmg_pred_path = tmp_path / "dmg_preds.json"
    dmg_pred_path.write_text(json.dumps(dmg_preds), encoding="utf-8")

    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    Image.new("RGB", (200, 200), color=(90, 90, 90)).save(clean_dir / "clean_0.jpg")
    Image.new("RGB", (200, 200), color=(90, 90, 90)).save(clean_dir / "clean_1.jpg")
    clean_preds_by_file = {
        "clean_0.jpg": [],
        "clean_1.jpg": [{"category_id": 1, "bbox": [10.0, 10.0, 30.0, 30.0], "score": 0.95}],
    }

    res = evaluate_combined_damaged_and_clean(
        damaged_gt_json=gt_path,
        damaged_pred_json=dmg_pred_path,
        clean_images_dir=clean_dir,
        clean_preds_by_filename=clean_preds_by_file,
        conf_threshold=0.25,
    )
    assert res["clean_only"]["numerator_clean_with_det"] == 1
    assert res["clean_only"]["denominator_clean_total"] == 2
    assert res["clean_only"]["clean_false_alarm_rate"] == 0.5
    assert res["clean_only"]["false_detections_per_clean_image"] == 0.5
    assert res["damaged_only"]["AP"] >= 0.99
    assert res["combined"]["AP"] < res["damaged_only"]["AP"]
