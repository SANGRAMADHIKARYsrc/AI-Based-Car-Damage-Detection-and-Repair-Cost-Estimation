"""TDD tests for CarDD Step 2 dent/scratch/crack deficit and FP/FN audit."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_cardd_class_deficit_audit_captures_missed_fn_wrong_class_and_high_conf_fp(tmp_path: Path):
    from src.experiments.audit_cardd_deficits import audit_cardd_predictions

    gt = {
        "images": [
            {"id": 1, "file_name": "0001.jpg", "width": 800, "height": 600},
            {"id": 2, "file_name": "0002.jpg", "width": 800, "height": 600},
        ],
        "categories": [
            {"id": 1, "name": "dent"},
            {"id": 2, "name": "scratch"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [50.0, 50.0, 100.0, 80.0], "area": 8000.0, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 2, "bbox": [200.0, 100.0, 120.0, 10.0], "area": 1200.0, "iscrowd": 0},
        ],
    }
    preds = [
        # Wrong class on img 1 (predicted scratch over GT dent with high IoU)
        {"image_id": 1, "category_id": 2, "bbox": [52.0, 52.0, 96.0, 76.0], "score": 0.72},
        # High-confidence unmatched FP on img 1 (candidate unannotated or glare FP)
        {"image_id": 1, "category_id": 1, "bbox": [400.0, 300.0, 60.0, 60.0], "score": 0.68},
    ]
    gt_p = tmp_path / "gt.json"
    pr_p = tmp_path / "pr.json"
    gt_p.write_text(json.dumps(gt), encoding="utf-8")
    pr_p.write_text(json.dumps(preds), encoding="utf-8")

    audit = audit_cardd_predictions(gt_p, pr_p, conf_threshold=0.25, iou_threshold=0.50)
    assert audit["per_class_summary"]["dent"]["fn"] == 1
    assert audit["per_class_summary"]["dent"]["fp"] == 1
    assert len(audit["missed_gt_examples"]) == 2
    assert any(x["same_box_wrong_class_candidate"] == "scratch" for x in audit["missed_gt_examples"])
    assert len(audit["high_conf_fp_examples"]) >= 1
    assert audit["high_conf_fp_examples"][0]["file_name"] == "0001.jpg"
