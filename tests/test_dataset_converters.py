"""TDD tests for CarDD polygon-to-YOLO-seg converter, CDDM splitter, and manifest checks."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.dataset_manifest import build_split_manifest, find_cross_split_duplicates
from src.utils.prepare_cardd_seg import (
    CARDD_CLASSES,
    convert_cardd_coco_to_yolo_seg,
    polygon_raster_iou,
)
from src.utils.prepare_cddm import prepare_cddm_splits


def test_cardd_coco_to_yolo_seg_roundtrip_and_filtering(tmp_path: Path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "car_001.jpg"
    Image.new("RGB", (200, 100), color=(120, 120, 120)).save(img_path)

    coco = {
        "images": [{"id": 10, "file_name": "car_001.jpg", "width": 200, "height": 100}],
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(CARDD_CLASSES)],
        "annotations": [
            {
                "id": 101,
                "image_id": 10,
                "category_id": 3,  # crack -> 0-indexed class 2
                "segmentation": [[20.0, 10.0, 100.0, 10.0, 100.0, 50.0, 20.0, 50.0]],
                "bbox": [20.0, 10.0, 80.0, 40.0],
                "area": 3200.0,
                "iscrowd": 0,
            },
            {
                "id": 102,
                "image_id": 10,
                "category_id": 1,
                "segmentation": [[10.0, 10.0, 15.0, 15.0]],  # degenerate <3 points -> skip
                "bbox": [10.0, 10.0, 5.0, 5.0],
                "area": 0.0,
                "iscrowd": 0,
            },
        ],
    }
    coco_json = tmp_path / "instances_train.json"
    coco_json.write_text(json.dumps(coco), encoding="utf-8")

    out_labels = tmp_path / "labels"
    summary = convert_cardd_coco_to_yolo_seg(coco_json, img_dir, out_labels)

    assert summary["images_processed"] == 1
    assert summary["valid_polygons"] == 1
    assert summary["skipped_degenerate"] == 1
    assert summary["mean_raster_iou"] >= 0.98

    lbl_text = (out_labels / "car_001.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lbl_text) == 1
    tokens = lbl_text[0].split()
    assert tokens[0] == "2"
    coords = [float(t) for t in tokens[1:]]
    assert all(0.0 <= v <= 1.0 for v in coords)
    assert polygon_raster_iou([20, 10, 100, 10, 100, 50, 20, 50], coords, 200, 100) >= 0.98


def test_cddm_disjoint_car_id_enforcement(tmp_path: Path):
    # Create synthetic split records with overlapping car_id -> must raise ValueError
    bad_records = {
        "train": [{"pair_id": "p1", "car_id": "C100", "distant": "d1.jpg", "closeup": "c1.jpg"}],
        "val": [{"pair_id": "p2", "car_id": "C100", "distant": "d2.jpg", "closeup": "c2.jpg"}],
        "test": [{"pair_id": "p3", "car_id": "C300", "distant": "d3.jpg", "closeup": "c3.jpg"}],
    }
    with pytest.raises(ValueError, match="car_id"):
        prepare_cddm_splits(bad_records, out_dir=tmp_path / "cddm_out")

    good_records = {
        "train": [{"pair_id": "p1", "car_id": "C100", "distant": "d1.jpg", "closeup": "c1.jpg"}],
        "val": [{"pair_id": "p2", "car_id": "C200", "distant": "d2.jpg", "closeup": "c2.jpg"}],
        "test": [{"pair_id": "p3", "car_id": "C300", "distant": "d3.jpg", "closeup": "c3.jpg"}],
    }
    res = prepare_cddm_splits(good_records, out_dir=tmp_path / "cddm_ok")
    assert res["splits"]["train"] == 1
    assert res["splits"]["val"] == 1
    assert res["splits"]["test"] == 1


def test_manifest_and_cross_split_duplicate_detection(tmp_path: Path):
    tr_dir = tmp_path / "train"
    te_dir = tmp_path / "test"
    tr_dir.mkdir()
    te_dir.mkdir()

    arr = np.random.default_rng(1).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr).save(tr_dir / "a.jpg")
    Image.fromarray(arr).save(te_dir / "b.jpg")  # exact duplicate across splits

    manifest = build_split_manifest({"train": tr_dir, "test": te_dir})
    assert manifest["total_images"] == 2
    dups = find_cross_split_duplicates(manifest)
    assert len(dups["exact_sha256_cross_split"]) == 1


def test_link_images_for_yolo_split_keeps_labels_sibling_path(tmp_path: Path):
    from ultralytics.data.utils import img2label_paths
    from src.utils.prepare_cardd_seg import link_images_for_yolo_split

    src_dir = tmp_path / "source_coco" / "train2017"
    src_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(src_dir / "000001.jpg")

    split_root = tmp_path / "cardd_yolo_seg" / "train"
    dst_images = split_root / "images"
    dst_labels = split_root / "labels"
    dst_labels.mkdir(parents=True)
    (dst_labels / "000001.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")

    count = link_images_for_yolo_split(src_dir, dst_images)
    assert count == 1
    assert not dst_images.is_symlink()
    resolved_img = (dst_images / "000001.jpg").resolve()
    assert resolved_img.parent == dst_images.resolve()
    lbl_resolved = Path(img2label_paths([str(resolved_img)])[0])
    assert lbl_resolved.exists()


def test_download_kaggle_dataset_zip_streams_and_cleans_zip(tmp_path: Path, monkeypatch):
    import io
    import urllib.request
    import zipfile
    from src.utils.prepare_cardd_seg import download_kaggle_dataset_zip

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("CarDD_COCO/annotations/instances_train2017.json", '{"images":[],"annotations":[]}')
    zip_bytes = buf.getvalue()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _FakeResp(zip_bytes))
    extract_dir = tmp_path / "dl_cardd"
    out = download_kaggle_dataset_zip("nasimetemadi/car-damage-detection", extract_dir)
    assert out == extract_dir
    assert (extract_dir / "CarDD_COCO/annotations/instances_train2017.json").exists()
    assert not list(tmp_path.glob("*.zip"))
