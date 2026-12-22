"""TDD tests for CDDM distant + close-up multi-view homography alignment and score fusion."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.multiview.cddm_fusion import estimate_view_homography, fuse_multiview_predictions
from src.multiview.evaluate_cddm import evaluate_cddm_multiview_predictions
from src.multiview.train_cddm_fusion import build_cddm_yolo_seg_from_coco


def test_homography_recovers_known_perspective_shift():
    rng = np.random.default_rng(7)
    distant = rng.integers(0, 255, size=(320, 320, 3), dtype=np.uint8)
    # Add rich textured circles/squares so ORB finds many consistent keypoints
    for i in range(40):
        x = int(rng.integers(30, 290))
        y = int(rng.integers(30, 290))
        cv2.circle(distant, (x, y), int(rng.integers(4, 12)), (int(rng.integers(50, 255)), 180, 90), -1)

    M = np.float32([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]])
    closeup = cv2.warpPerspective(distant, M, (320, 320))

    res = estimate_view_homography(closeup, distant, min_inliers=12, min_inlier_ratio=0.25)
    assert res["accepted"] is True
    assert res["H"] is not None
    assert res["inliers"] >= 12


def test_homography_gate_rejects_blank_and_uses_score_fallback():
    blank_a = np.full((128, 128, 3), 120, dtype=np.uint8)
    blank_b = np.full((128, 128, 3), 140, dtype=np.uint8)
    res = estimate_view_homography(blank_a, blank_b, min_inliers=12)
    assert res["accepted"] is False
    assert res["H"] is None

    distant_preds = [{"bbox_xyxy": [20.0, 20.0, 60.0, 60.0], "score": 0.55, "label": 1}]
    closeup_preds = [{"bbox_xyxy": [10.0, 10.0, 100.0, 100.0], "score": 0.85, "label": 1}]

    fused = fuse_multiview_predictions(
        distant_preds=distant_preds,
        closeup_preds=closeup_preds,
        homography=None,
    )
    assert fused["fusion_mode"] == "score_fallback"
    assert fused["predictions"][0]["score"] > 0.55
    assert fused["predictions"][0]["label"] == 1


def test_cddm_evaluator_and_yolo_seg_builder(tmp_path: Path):
    # Two car_id-disjoint pairs (1 in train, 1 in val), textured so homography succeeds on val pair
    rng = np.random.default_rng(11)
    distant_arr = rng.integers(0, 255, size=(240, 240, 3), dtype=np.uint8)
    for _ in range(35):
        cx, cy = int(rng.integers(25, 215)), int(rng.integers(25, 215))
        cv2.circle(distant_arr, (cx, cy), 8, (220, 140, 60), -1)
    shift = np.float32([[1.0, 0.0, 10.0], [0.0, 1.0, -6.0], [0.0, 0.0, 1.0]])
    closeup_arr = cv2.warpPerspective(distant_arr, shift, (240, 240))

    img_dir = tmp_path / "cddm_imgs"
    img_dir.mkdir()
    Image.fromarray(distant_arr).save(img_dir / "tr_d.jpg")
    Image.fromarray(closeup_arr).save(img_dir / "tr_c.jpg")
    Image.fromarray(distant_arr).save(img_dir / "va_d.jpg")
    Image.fromarray(closeup_arr).save(img_dir / "va_c.jpg")

    coco_gt = {
        "images": [
            {"id": 1, "file_name": "tr_d.jpg", "width": 240, "height": 240},
            {"id": 2, "file_name": "va_d.jpg", "width": 240, "height": 240},
            {"id": 3, "file_name": "va_c.jpg", "width": 240, "height": 240},
        ],
        "categories": [{"id": 1, "name": "scratch"}, {"id": 2, "name": "dent"}],
        "annotations": [
            {
                "id": 10,
                "image_id": 1,
                "category_id": 1,
                "bbox": [40.0, 40.0, 80.0, 80.0],
                "area": 6400.0,
                "segmentation": [[40.0, 40.0, 120.0, 40.0, 120.0, 120.0, 40.0, 120.0]],
                "iscrowd": 0,
            },
            {
                "id": 11,
                "image_id": 2,
                "category_id": 1,
                "bbox": [50.0, 50.0, 90.0, 90.0],
                "area": 8100.0,
                "segmentation": [[50.0, 50.0, 140.0, 50.0, 140.0, 140.0, 50.0, 140.0]],
                "iscrowd": 0,
            },
            {
                "id": 12,
                "image_id": 3,
                "category_id": 1,
                "bbox": [60.0, 44.0, 90.0, 90.0],
                "area": 8100.0,
                "segmentation": [[60.0, 44.0, 150.0, 44.0, 150.0, 134.0, 60.0, 134.0]],
                "iscrowd": 0,
            },
        ],
    }
    gt_json = tmp_path / "cddm_gt.json"
    gt_json.write_text(json.dumps(coco_gt), encoding="utf-8")

    split_records = {
        "train": [{"car_id": "car_1", "distant_image": "tr_d.jpg", "closeup_image": "tr_c.jpg"}],
        "val": [{"car_id": "car_2", "distant_image": "va_d.jpg", "closeup_image": "va_c.jpg"}],
    }
    built = build_cddm_yolo_seg_from_coco(
        coco_json=gt_json,
        images_dir=img_dir,
        split_records=split_records,
        out_dir=tmp_path / "cddm_yolo",
        view="distant",
    )
    assert Path(built["data_yaml"]).exists()
    assert built["splits"]["train"]["num_images"] == 1
    assert built["splits"]["val"]["num_images"] == 1

    # Evaluate val pair (image_id 2 = distant, 3 = closeup)
    val_gt = {
        "images": [{"id": 2, "file_name": "va_d.jpg", "width": 240, "height": 240}],
        "categories": coco_gt["categories"],
        "annotations": [coco_gt["annotations"][1]],
    }
    val_gt_json = tmp_path / "val_gt.json"
    val_gt_json.write_text(json.dumps(val_gt), encoding="utf-8")

    dist_preds = [{"image_id": 2, "category_id": 1, "bbox": [50.0, 50.0, 90.0, 90.0], "score": 0.45}]
    close_preds = [{"image_id": 3, "category_id": 1, "bbox": [60.0, 44.0, 90.0, 90.0], "score": 0.90}]
    dist_json = tmp_path / "dist_preds.json"
    close_json = tmp_path / "close_preds.json"
    dist_json.write_text(json.dumps(dist_preds), encoding="utf-8")
    close_json.write_text(json.dumps(close_preds), encoding="utf-8")

    pairs = [{"pair_id": "p2", "car_id": "car_2", "distant_image_id": 2, "closeup_image_id": 3, "distant_file": "va_d.jpg", "closeup_file": "va_c.jpg"}]
    res = evaluate_cddm_multiview_predictions(
        distant_gt_json=val_gt_json,
        distant_preds_json=dist_json,
        closeup_preds_json=close_json,
        pairs=pairs,
        images_dir=img_dir,
        work_dir=tmp_path / "eval_work",
        iou_type="bbox",
    )
    assert res["num_pairs"] == 1
    assert res["homography_accept_rate"] == 1.0
    assert res["modes"]["homography_gated"]["AP50"] >= 0.99
