"""TDD tests for full VeHIDE COCO remapping & evaluation excluding mat_bo_phan."""

import json
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.train_domain_adapted import build_harmonized_cardd_vehide_dataset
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


def test_harmonized_cardd_vehide_dataset_prefixes_files_and_excludes_mat_bo_phan(tmp_path: Path):
    cardd_root = tmp_path / "cardd_yolo"
    for split in ("train", "val"):
        (cardd_root / split / "images").mkdir(parents=True)
        (cardd_root / split / "labels").mkdir(parents=True)
        Image.new("RGB", (200, 100), color=(90, 90, 90)).save(cardd_root / split / "images" / "000001.jpg")
        (cardd_root / split / "labels" / "000001.txt").write_text("0 0.2 0.2 0.6 0.2 0.6 0.8 0.2 0.8\n", encoding="utf-8")

    # VeHIDE uses the SAME filename 000001.jpg to verify prefixing prevents collision
    vh_img_dir = tmp_path / "vehide_tr_imgs"
    vh_img_dir.mkdir()
    Image.new("RGB", (300, 200), color=(40, 60, 80)).save(vh_img_dir / "000001.jpg")

    vh_train_json = {
        "images": [{"id": 1, "file_name": "000001.jpg", "width": 300, "height": 200}],
        "categories": [
            {"id": 1, "name": "tray_son"},
            {"id": 2, "name": "mop_lom"},
            {"id": 7, "name": "mat_bo_phan"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [30.0, 20.0, 60.0, 40.0],
                "segmentation": [[30.0, 20.0, 90.0, 20.0, 90.0, 60.0, 30.0, 60.0]],
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 7,
                "bbox": [0.0, 0.0, 250.0, 180.0],
                "segmentation": [[0.0, 0.0, 250.0, 0.0, 250.0, 180.0, 0.0, 180.0]],
                "iscrowd": 0,
            },
        ],
    }
    vh_json_path = tmp_path / "instances_vehide_train.json"
    vh_json_path.write_text(json.dumps(vh_train_json), encoding="utf-8")

    out_dir = tmp_path / "joint_yolo"
    res = build_harmonized_cardd_vehide_dataset(
        cardd_yolo_root=cardd_root,
        vehide_train_json=vh_json_path,
        vehide_train_images_dir=vh_img_dir,
        out_dir=out_dir,
    )
    assert res["train_cardd_images"] == 1
    assert res["train_vehide_images"] == 1
    assert res["vehide_excluded_mat_bo_phan"] == 1
    assert (out_dir / "train" / "images" / "cardd_000001.jpg").exists()
    assert (out_dir / "train" / "images" / "vehide_000001.jpg").exists()
    vh_lbl = (out_dir / "train" / "labels" / "vehide_000001.txt").read_text(encoding="utf-8").strip()
    assert vh_lbl.startswith("1 ")  # scratch == class 1, only 1 line since mat_bo_phan excluded
    assert len(vh_lbl.splitlines()) == 1
    assert Path(res["data_yaml"]).exists()
