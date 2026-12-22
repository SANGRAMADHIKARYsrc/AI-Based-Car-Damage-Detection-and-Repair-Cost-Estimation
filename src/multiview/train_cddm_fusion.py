"""CDDM distant + close-up dataset builder and paired segmentation trainer."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.train_cloud_detector import train_cloud_detector
from src.utils.prepare_cardd_seg import _select_valid_polygon, polygon_raster_iou
from src.utils.prepare_cddm import prepare_cddm_splits


def build_cddm_yolo_seg_from_coco(
    coco_json: Path,
    images_dir: Path,
    split_records: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
    view: str = "distant",
) -> Dict[str, Any]:
    """Convert CDDM COCO polygons to YOLO-seg labels while enforcing car_id split isolation."""
    if view not in {"distant", "closeup"}:
        raise ValueError(f"view must be 'distant' or 'closeup', got '{view}'")

    out_root = Path(out_dir)
    manifest_summary = prepare_cddm_splits(split_records, out_root / "manifests")

    coco = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    cats = sorted(coco.get("categories", []), key=lambda c: int(c["id"]))
    cat_id_to_yolo = {int(c["id"]): idx for idx, c in enumerate(cats)}
    class_names = [str(c["name"]) for c in cats]

    img_by_name = {str(im["file_name"]): im for im in coco.get("images", [])}
    anns_by_img_id: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        anns_by_img_id.setdefault(int(ann["image_id"]), []).append(ann)

    src_images_dir = Path(images_dir)
    key_field = "distant_image" if view == "distant" else "closeup_image"

    split_stats: Dict[str, Any] = {}
    for split_name, recs in split_records.items():
        img_out_dir = out_root / split_name / "images"
        lbl_out_dir = out_root / split_name / "labels"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        valid_polys = 0
        ious: List[float] = []
        linked = 0

        for rec in recs:
            file_name = str(rec[key_field])
            src_img = src_images_dir / file_name
            if not src_img.exists():
                continue

            dst_img = img_out_dir / Path(file_name).name
            if not dst_img.exists():
                try:
                    os.link(src_img, dst_img)
                except OSError:
                    shutil.copy2(src_img, dst_img)
            linked += 1

            meta = img_by_name.get(file_name) or img_by_name.get(Path(file_name).name)
            lines: List[str] = []
            if meta is not None:
                width, height = int(meta.get("width", 0)), int(meta.get("height", 0))
                if width <= 0 or height <= 0:
                    with Image.open(src_img) as im:
                        width, height = im.size
                for ann in anns_by_img_id.get(int(meta["id"]), []):
                    if int(ann.get("iscrowd", 0)) == 1:
                        continue
                    cid = int(ann["category_id"])
                    if cid not in cat_id_to_yolo:
                        continue
                    poly = _select_valid_polygon(ann.get("segmentation"))
                    if poly is None:
                        continue
                    norm = [
                        min(max(val / float(width if idx % 2 == 0 else height), 0.0), 1.0)
                        for idx, val in enumerate(poly)
                    ]
                    ious.append(polygon_raster_iou(poly, norm, width, height))
                    coord_str = " ".join(f"{v:.6f}" for v in norm)
                    lines.append(f"{cat_id_to_yolo[cid]} {coord_str}")
                    valid_polys += 1

            (lbl_out_dir / f"{Path(file_name).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )

        split_stats[split_name] = {
            "num_images": linked,
            "valid_polygons": valid_polys,
            "mean_raster_iou": float(sum(ious) / len(ious)) if ious else 1.0,
        }

    data_cfg: Dict[str, Any] = {
        "path": str(out_root),
        "train": "train/images" if "train" in split_records else "val/images",
        "val": "val/images" if "val" in split_records else "train/images",
        "nc": len(class_names),
        "names": {i: n for i, n in enumerate(class_names)},
    }
    if "test" in split_records:
        data_cfg["test"] = "test/images"

    yaml_path = out_root / f"data_{view}_seg.yaml"
    yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    return {
        "data_yaml": str(yaml_path),
        "view": view,
        "categories": class_names,
        "splits": split_stats,
        "manifest": manifest_summary,
    }


def train_cddm_paired_models(
    distant_data_yaml: Path,
    closeup_data_yaml: Path,
    project_dir: Path,
    model_spec: str = "configs/phase_b/yolo26_seg_p2.yaml",
    scale: str = "s",
    pretrained: str = "yolo26s-seg.pt",
    imgsz: int = 800,
    epochs: int = 60,
    batch: int = 8,
    patience: int = 15,
    seed: int = 42,
    device: str | None = None,
) -> Dict[str, Any]:
    """Train separate distant-context and close-up-detail CDDM segmentation branches."""
    distant_res = train_cloud_detector(
        model_spec=model_spec,
        scale=scale,
        pretrained=pretrained,
        data_yaml=distant_data_yaml,
        project_dir=project_dir,
        run_name=f"cddm_distant_{scale}_{imgsz}",
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        seed=seed,
        device=device,
    )
    closeup_res = train_cloud_detector(
        model_spec=model_spec,
        scale=scale,
        pretrained=pretrained,
        data_yaml=closeup_data_yaml,
        project_dir=project_dir,
        run_name=f"cddm_closeup_{scale}_{imgsz}",
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        seed=seed,
        device=device,
    )
    return {"distant": distant_res, "closeup": closeup_res}
