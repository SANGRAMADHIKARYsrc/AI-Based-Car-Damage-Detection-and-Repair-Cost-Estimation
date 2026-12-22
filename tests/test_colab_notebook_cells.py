"""End-to-end verification of Colab notebook cells, module reload hygiene, and Ultralytics YOLODataset loading."""

import ast
import json
import sys
from pathlib import Path

import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.prepare_cardd_seg import (
    CARDD_CLASSES,
    convert_cardd_coco_to_yolo_seg,
    link_images_for_yolo_split,
)


def test_colab_notebook_code_syntax_and_stale_module_guard():
    for nb_name in ("phase_b_colab_master.ipynb", "phase_b_kaggle_t4x2.ipynb"):
        nb = json.loads((REPO_ROOT / "notebooks" / nb_name).read_text(encoding="utf-8"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4

        for idx, src in enumerate(code_cells):
            cleaned_lines = []
            for line in src.splitlines():
                stripped = line.lstrip()
                if stripped.startswith(("!", "%")):
                    cleaned_lines.append("")
                else:
                    cleaned_lines.append(line)
            ast.parse("\n".join(cleaned_lines), filename=f"{nb_name}_cell_{idx}.py")

        cell1 = code_cells[0]
        assert "reset" in cell1 and "origin/main" in cell1
        assert "sys.modules" in cell1

    kaggle_nb = json.loads((REPO_ROOT / "notebooks" / "phase_b_kaggle_t4x2.ipynb").read_text(encoding="utf-8"))
    k_cells = "\n".join("".join(c["source"]) for c in kaggle_nb["cells"] if c["cell_type"] == "code")
    assert "/kaggle/working/cardd_yolo_seg" not in k_cells
    assert "/tmp/cardd_yolo_seg" in k_cells
    assert "/tmp/car-damage-ai" in k_cells
    assert "kagglehub.dataset_download" not in k_cells
    assert "download_kaggle_dataset_zip" in k_cells


def test_converted_yolo_seg_loads_in_ultralytics_dataset(tmp_path: Path):
    from ultralytics.data.dataset import YOLODataset

    coco_dir = tmp_path / "CarDD_COCO"
    tr_img_dir = coco_dir / "train2017"
    tr_img_dir.mkdir(parents=True)
    Image.new("RGB", (200, 100), color=(110, 120, 130)).save(tr_img_dir / "000001.jpg")

    coco = {
        "images": [{"id": 1, "file_name": "000001.jpg", "width": 200, "height": 100}],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CARDD_CLASSES)],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [[20.0, 20.0, 120.0, 20.0, 120.0, 80.0, 20.0, 80.0]],
                "bbox": [20.0, 20.0, 100.0, 60.0],
                "area": 6000.0,
                "iscrowd": 0,
            }
        ],
    }
    coco_json = tmp_path / "instances_train2017.json"
    coco_json.write_text(json.dumps(coco), encoding="utf-8")

    yolo_root = tmp_path / "cardd_yolo_seg"
    convert_cardd_coco_to_yolo_seg(coco_json, tr_img_dir, yolo_root / "train" / "labels")
    link_images_for_yolo_split(tr_img_dir, yolo_root / "train" / "images")

    data_cfg = {
        "path": str(yolo_root),
        "train": "train/images",
        "val": "train/images",
        "nc": len(CARDD_CLASSES),
        "names": {i: n for i, n in enumerate(CARDD_CLASSES)},
    }
    data_yaml = yolo_root / "data_seg.yaml"
    data_yaml.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    ds = YOLODataset(
        img_path=str(yolo_root / "train" / "images"),
        imgsz=256,
        augment=False,
        data=data_cfg,
        task="segment",
    )
    assert len(ds) == 1
    assert len(ds.labels[0]["segments"]) == 1
    assert int(ds.labels[0]["cls"][0][0]) == 0
