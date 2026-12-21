"""TDD tests for 7-class predicted-crop + Sobel background FP verifier and kill-switch gate."""

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.train_fp_verifier import (
    BACKGROUND_CLASS_IDX,
    VERIFIER_CLASSES,
    SobelFPVerifier,
    compare_detector_vs_verified_e2e,
    compute_sobel_channel,
    extract_predicted_crops_with_background,
    make_4ch_sobel_tensor,
)


def test_sobel_4ch_tensor_shape_and_verifier_forward():
    assert len(VERIFIER_CLASSES) == 7
    assert VERIFIER_CLASSES[BACKGROUND_CLASS_IDX] == "background_fp"

    crop = np.zeros((100, 120, 3), dtype=np.uint8)
    crop[30:70, 40:80] = 220  # sharp synthetic scratch/edge step
    sobel = compute_sobel_channel(crop)
    assert sobel.shape == (100, 120)
    assert sobel.max() > 0.1

    tensor = make_4ch_sobel_tensor(crop, img_size=224)
    assert tensor.shape == (4, 224, 224)
    assert tensor.dtype == torch.float32

    model = SobelFPVerifier(backbone_name="convnext_tiny", num_classes=7, in_channels=4, pretrained=False)
    logits = model(tensor.unsqueeze(0))
    assert logits.shape == (1, 7)


def test_extract_predicted_crops_with_background_labeling():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    gt_boxes = [{"bbox_xyxy": [20.0, 20.0, 80.0, 80.0], "label": 1}]
    pred_boxes = [
        {"bbox_xyxy": [22.0, 22.0, 78.0, 78.0], "score": 0.85, "label": 1},   # TP match -> label 1
        {"bbox_xyxy": [130.0, 130.0, 180.0, 180.0], "score": 0.60, "label": 0},  # FP -> background_fp (6)
        {"bbox_xyxy": [45.0, 45.0, 100.0, 100.0], "score": 0.50, "label": 1},  # ambiguous IoU -> skipped
    ]
    samples = extract_predicted_crops_with_background(
        image_rgb=img,
        pred_boxes=pred_boxes,
        gt_boxes=gt_boxes,
        tp_iou_thr=0.50,
        bg_iou_thr=0.10,
    )
    labels = [s["label"] for s in samples]
    assert labels == [1, BACKGROUND_CLASS_IDX]


def test_e2e_kill_switch_gate_detects_improvement_vs_regression():
    gt_by_image = {
        "damage_1.jpg": [{"bbox_xyxy": [10.0, 10.0, 60.0, 60.0], "label": 0}],
        "clean_1.jpg": [],
    }
    raw_preds = {
        "damage_1.jpg": [
            {"bbox_xyxy": [12.0, 12.0, 58.0, 58.0], "score": 0.80, "label": 0},
            {"bbox_xyxy": [100.0, 100.0, 140.0, 140.0], "score": 0.45, "label": 1},
        ],
        "clean_1.jpg": [
            {"bbox_xyxy": [20.0, 20.0, 70.0, 70.0], "score": 0.40, "label": 0},
        ],
    }
    good_verifier_probs = {
        "damage_1.jpg": [
            [0.90, 0.05, 0.01, 0.01, 0.01, 0.01, 0.01],  # confirms class 0
            [0.02, 0.03, 0.01, 0.01, 0.01, 0.02, 0.90],  # rejects FP!
        ],
        "clean_1.jpg": [
            [0.05, 0.01, 0.01, 0.01, 0.01, 0.01, 0.90],  # rejects clean-car FP!
        ],
    }
    res = compare_detector_vs_verified_e2e(
        gt_by_image=gt_by_image,
        det_preds_by_image=raw_preds,
        verifier_probs_by_image=good_verifier_probs,
        clean_image_names={"clean_1.jpg"},
        bg_reject_thr=0.50,
    )
    assert res["verified"]["f1"] > res["detector_only"]["f1"]
    assert res["verified"]["clean_specificity"] == 1.0
    assert res["verifier_improves_e2e"] is True


def test_predicted_crop_dataset_and_mini_train_step(tmp_path: Path):
    from src.classification.train_fp_verifier import PredictedCropDataset, fit_fp_verifier_model

    crops = [
        {"crop_rgb": np.full((48, 48, 3), 80, dtype=np.uint8), "label": 0},
        {"crop_rgb": np.full((48, 48, 3), 150, dtype=np.uint8), "label": 6},
        {"crop_rgb": np.full((48, 48, 3), 200, dtype=np.uint8), "label": 1},
        {"crop_rgb": np.full((48, 48, 3), 40, dtype=np.uint8), "label": 6},
    ]
    ds = PredictedCropDataset(crops, img_size=64, is_train=True)
    x0, y0 = ds[0]
    assert x0.shape == (4, 64, 64)
    assert y0 == 0

    ckpt_path = tmp_path / "verifier_best.pt"
    summary = fit_fp_verifier_model(
        train_samples=crops,
        val_samples=crops,
        backbone_name="resnet50",
        img_size=64,
        epochs=1,
        batch_size=2,
        pretrained=False,
        out_ckpt=ckpt_path,
        device="cpu",
    )
    assert ckpt_path.exists()
    assert summary["epochs_trained"] == 1
    assert "best_val_acc" in summary


def test_load_coco_boxes_by_filename_converts_xywh_to_xyxy(tmp_path: Path):
    import json
    from src.classification.train_fp_verifier import load_coco_boxes_by_filename

    gt = {
        "images": [{"id": 10, "file_name": "a.jpg", "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "dent"}, {"id": 2, "name": "scratch"}],
        "annotations": [{"id": 1, "image_id": 10, "category_id": 2, "bbox": [10.0, 20.0, 40.0, 30.0]}],
    }
    preds = [{"image_id": 10, "category_id": 2, "bbox": [12.0, 22.0, 38.0, 28.0], "score": 0.77}]
    gt_p = tmp_path / "gt.json"
    pred_p = tmp_path / "pred.json"
    gt_p.write_text(json.dumps(gt), encoding="utf-8")
    pred_p.write_text(json.dumps(preds), encoding="utf-8")

    gt_map, pred_map = load_coco_boxes_by_filename(gt_p, pred_p)
    assert gt_map["a.jpg"] == [{"bbox_xyxy": [10.0, 20.0, 50.0, 50.0], "label": 1}]
    assert pred_map["a.jpg"] == [{"bbox_xyxy": [12.0, 22.0, 50.0, 50.0], "label": 1, "score": 0.77}]
