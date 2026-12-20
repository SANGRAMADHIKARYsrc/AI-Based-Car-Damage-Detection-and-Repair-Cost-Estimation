"""TDD tests for full VeHIDE COCO remapping & evaluation excluding mat_bo_phan."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiments.generalization_eval import evaluate_vehide_coco


def test_vehide_coco_excludes_mat_bo_phan_and_evaluates_mapped_classes(tmp_path: Path):
    # Synthetic VeHIDE-style COCO GT with 1 mapped scratch, 1 mapped dent, 1 excluded mat_bo_phan
    vehide_gt = {
        "images": [
            {"id": 1, "file_name": "vh_001.jpg", "width": 300, "height": 200},
            {"id": 2, "file_name": "vh_002.jpg", "width": 300, "height": 200},
        ],
        "categories": [
            {"id": 1, "name": "tray_son"},
            {"id": 2, "name": "mop_lom"},
            {"id": 7, "name": "mat_bo_phan"},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [20.0, 20.0, 60.0, 40.0], "area": 2400.0, "iscrowd": 0},
            {"id": 11, "image_id": 1, "category_id": 7, "bbox": [0.0, 0.0, 290.0, 190.0], "area": 55100.0, "iscrowd": 0},
            {"id": 12, "image_id": 2, "category_id": 2, "bbox": [50.0, 50.0, 80.0, 50.0], "area": 4000.0, "iscrowd": 0},
        ],
    }
    gt_path = tmp_path / "vehide_gt.json"
    gt_path.write_text(json.dumps(vehide_gt), encoding="utf-8")

    # CarDD canonical model predictions (0-indexed: 1=scratch, 0=dent)
    cardd_preds = [
        {"image_id": 1, "category_idx": 1, "bbox": [20.0, 20.0, 60.0, 40.0], "score": 0.95},
        {"image_id": 2, "category_idx": 0, "bbox": [50.0, 50.0, 80.0, 50.0], "score": 0.92},
    ]
    pred_path = tmp_path / "cardd_preds.json"
    pred_path.write_text(json.dumps(cardd_preds), encoding="utf-8")

    summary = evaluate_vehide_coco(
        vehide_gt_json=gt_path,
        cardd_preds_json=pred_path,
        work_dir=tmp_path / "work",
        iou_type="bbox",
    )
    assert summary["num_images_evaluated"] == 2
    assert summary["excluded_annotations_count"] == 1
    assert "mat_bo_phan" in summary["excluded_categories"]
    assert summary["coco_metrics"]["AP50"] >= 0.99
    assert summary["coco_metrics"]["per_class_AP"]["scratch"] >= 0.99
    assert summary["coco_metrics"]["per_class_AP"]["dent"] >= 0.99
    assert "tire flat" in summary["absent_cardd_classes"]
