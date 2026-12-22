"""Phase B — Harmonized CarDD + VeHIDE multi-domain segmentation dataset builder & trainer."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.train_cloud_detector import train_cloud_detector
from src.experiments.generalization_eval import (
    VEHIDE_CAT_TO_CARDD,
    VEHIDE_EXCLUDED_CATEGORIES,
)
from src.utils.prepare_cardd_seg import (
    CARDD_CLASSES,
    CARDD_CLASS_TO_ID,
    _select_valid_polygon,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_VEHIDE_NAME_TO_CARDD = {
    "tray_son": "scratch",
    "mop_lom": "dent",
    "rach": "crack",
    "be_den": "lamp broken",
    "vo_kinh": "glass shatter",
    "thung": "crack",
}


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _index_images(root_dir: Path) -> Dict[str, Path]:
    root = Path(root_dir)
    if not root.exists():
        return {}
    return {
        p.name: p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


def _build_vehide_cat_to_cardd_idx(categories: List[Dict[str, Any]]) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    for cat in categories:
        cid = int(cat["id"])
        cname = str(cat.get("name", "")).strip().lower()
        if cname in VEHIDE_EXCLUDED_CATEGORIES:
            continue
        cardd_name = _VEHIDE_NAME_TO_CARDD.get(cname) or VEHIDE_CAT_TO_CARDD.get(cid)
        if cardd_name and cardd_name in CARDD_CLASS_TO_ID:
            mapping[cid] = CARDD_CLASS_TO_ID[cardd_name]
    return mapping


def build_harmonized_cardd_vehide_dataset(
    cardd_yolo_root: Path,
    vehide_train_json: Path,
    vehide_train_images_dir: Path,
    out_dir: Path,
    max_vehide_images: Optional[int] = None,
) -> Dict[str, Any]:
    """Combine CarDD train + VeHIDE train (excluding mat_bo_phan) with zero val/test leakage."""
    cardd_root = Path(cardd_yolo_root)
    out_root = Path(out_dir)
    tr_img_out = out_root / "train" / "images"
    tr_lbl_out = out_root / "train" / "labels"
    va_img_out = out_root / "val" / "images"
    va_lbl_out = out_root / "val" / "labels"
    for d in (tr_img_out, tr_lbl_out, va_img_out, va_lbl_out):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy/link CarDD train and val with prefix to prevent filename collision with VeHIDE
    cardd_tr_count = 0
    for img_p in sorted((cardd_root / "train" / "images").iterdir()):
        if not img_p.is_file() or img_p.suffix.lower() not in IMAGE_EXTS:
            continue
        _link_or_copy(img_p, tr_img_out / f"cardd_{img_p.name}")
        lbl_p = cardd_root / "train" / "labels" / f"{img_p.stem}.txt"
        dst_lbl = tr_lbl_out / f"cardd_{img_p.stem}.txt"
        dst_lbl.write_text(lbl_p.read_text(encoding="utf-8") if lbl_p.exists() else "", encoding="utf-8")
        cardd_tr_count += 1

    cardd_va_count = 0
    val_img_src = cardd_root / "val" / "images"
    if val_img_src.exists():
        for img_p in sorted(val_img_src.iterdir()):
            if not img_p.is_file() or img_p.suffix.lower() not in IMAGE_EXTS:
                continue
            _link_or_copy(img_p, va_img_out / f"cardd_{img_p.name}")
            lbl_p = cardd_root / "val" / "labels" / f"{img_p.stem}.txt"
            dst_lbl = va_lbl_out / f"cardd_{img_p.stem}.txt"
            dst_lbl.write_text(lbl_p.read_text(encoding="utf-8") if lbl_p.exists() else "", encoding="utf-8")
            cardd_va_count += 1

    # 2. Convert strictly VeHIDE train annotations into canonical 0..5 CarDD YOLO-seg labels
    vh_coco = json.loads(Path(vehide_train_json).read_text(encoding="utf-8"))
    cat_map = _build_vehide_cat_to_cardd_idx(vh_coco.get("categories", []))
    img_index = _index_images(vehide_train_images_dir)

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    excluded_mat_bo_phan = 0
    for ann in vh_coco.get("annotations", []):
        cid = int(ann["category_id"])
        if cid not in cat_map:
            excluded_mat_bo_phan += 1
            continue
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    vh_images = list(vh_coco.get("images", []))
    if max_vehide_images is not None:
        vh_images = vh_images[: int(max_vehide_images)]

    vh_tr_count = 0
    vh_valid_polys = 0
    for im_meta in vh_images:
        fname = str(im_meta["file_name"])
        src_img = img_index.get(Path(fname).name)
        if src_img is None or not src_img.exists():
            continue

        iid = int(im_meta["id"])
        width, height = int(im_meta.get("width", 0)), int(im_meta.get("height", 0))
        if width <= 0 or height <= 0:
            with Image.open(src_img) as im:
                width, height = im.size

        lines: List[str] = []
        for ann in anns_by_img.get(iid, []):
            if int(ann.get("iscrowd", 0)) == 1:
                continue
            cls_idx = cat_map[int(ann["category_id"])]
            poly = _select_valid_polygon(ann.get("segmentation"))
            if poly is None and "bbox" in ann:
                x, y, bw, bh = [float(v) for v in ann["bbox"]]
                if bw > 1.0 and bh > 1.0:
                    poly = [x, y, x + bw, y, x + bw, y + bh, x, y + bh]
            if poly is None:
                continue

            norm = [
                min(max(val / float(width if idx % 2 == 0 else height), 0.0), 1.0)
                for idx, val in enumerate(poly)
            ]
            coord_str = " ".join(f"{v:.6f}" for v in norm)
            lines.append(f"{cls_idx} {coord_str}")
            vh_valid_polys += 1

        if not lines:
            continue

        stem = Path(src_img.name).stem
        _link_or_copy(src_img, tr_img_out / f"vehide_{src_img.name}")
        (tr_lbl_out / f"vehide_{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        vh_tr_count += 1

    data_cfg = {
        "path": str(out_root),
        "train": "train/images",
        "val": "val/images",
        "nc": len(CARDD_CLASSES),
        "names": {i: n for i, n in enumerate(CARDD_CLASSES)},
    }
    data_yaml = out_root / "data_joint_seg.yaml"
    data_yaml.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    return {
        "data_yaml": str(data_yaml),
        "train_cardd_images": cardd_tr_count,
        "val_cardd_images": cardd_va_count,
        "train_vehide_images": vh_tr_count,
        "vehide_valid_polygons": vh_valid_polys,
        "vehide_excluded_mat_bo_phan": excluded_mat_bo_phan,
    }


def train_domain_adapted_detector(
    cardd_yolo_root: Path,
    vehide_train_json: Path,
    vehide_train_images_dir: Path,
    joint_dataset_dir: Path,
    project_dir: Path,
    run_name: str = "yolo26s_seg_p2v2_cardd_vehide",
    model_spec: str = "configs/phase_b/yolo26_seg_p2.yaml",
    scale: str = "s",
    pretrained: str | None = "yolo26s-seg.pt",
    imgsz: int = 800,
    epochs: int = 50,
    batch: int = 8,
    patience: int = 12,
    seed: int = 42,
    device: str | None = None,
) -> Dict[str, Any]:
    """Build harmonized CarDD+VeHIDE dataset and fine-tune multi-domain segmentation detector."""
    prep_summary = build_harmonized_cardd_vehide_dataset(
        cardd_yolo_root=cardd_yolo_root,
        vehide_train_json=vehide_train_json,
        vehide_train_images_dir=vehide_train_images_dir,
        out_dir=joint_dataset_dir,
    )
    train_res = train_cloud_detector(
        model_spec=model_spec,
        scale=scale,
        pretrained=pretrained,
        data_yaml=Path(prep_summary["data_yaml"]),
        project_dir=project_dir,
        run_name=run_name,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        seed=seed,
        device=device,
    )
    return {"dataset": prep_summary, "training": train_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train harmonized CarDD + VeHIDE detector.")
    parser.add_argument("--cardd-root", type=Path, required=True)
    parser.add_argument("--vehide-train-json", type=Path, required=True)
    parser.add_argument("--vehide-train-images", type=Path, required=True)
    parser.add_argument("--joint-dir", type=Path, default=Path("/content/cardd_vehide_joint_seg"))
    parser.add_argument("--project", type=Path, default=Path("models/phase_b/detection"))
    parser.add_argument("--name", default="yolo26s_seg_p2v2_cardd_vehide")
    parser.add_argument("--model", default="configs/phase_b/yolo26_seg_p2.yaml")
    parser.add_argument("--scale", default="s")
    parser.add_argument("--pretrained", default="yolo26s-seg.pt")
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    res = train_domain_adapted_detector(
        cardd_yolo_root=args.cardd_root,
        vehide_train_json=args.vehide_train_json,
        vehide_train_images_dir=args.vehide_train_images,
        joint_dataset_dir=args.joint_dir,
        project_dir=args.project,
        run_name=args.name,
        model_spec=args.model,
        scale=args.scale,
        pretrained=args.pretrained,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
