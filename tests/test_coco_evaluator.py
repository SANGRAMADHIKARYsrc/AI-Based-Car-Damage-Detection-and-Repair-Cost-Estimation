"""TDD tests for official COCO Box & Mask evaluator and clean-car negative benchmark."""

import json
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.evaluate_coco_ap import (
    evaluate_clean_car_negatives,
    evaluate_coco_predictions,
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
