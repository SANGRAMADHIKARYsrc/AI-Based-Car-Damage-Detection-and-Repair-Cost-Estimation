"""Convert CarDD COCO polygon annotations to YOLO segmentation labels with raster IoU QA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CARDD_CLASSES: List[str] = [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat",
]
CARDD_CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CARDD_CLASSES)}


def _normalize_cat_name(name: str) -> str:
    return name.strip().lower().replace("_", " ").replace("-", " ")


def _build_category_id_mapping(categories: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    """Map COCO category IDs to canonical 0-indexed CarDD class IDs."""
    mapping: Dict[int, int] = {}
    for cat in categories:
        raw_id = int(cat["id"])
        norm_name = _normalize_cat_name(str(cat.get("name", "")))
        if norm_name in CARDD_CLASS_TO_ID:
            mapping[raw_id] = CARDD_CLASS_TO_ID[norm_name]
        elif 1 <= raw_id <= len(CARDD_CLASSES):
            mapping[raw_id] = raw_id - 1
    return mapping


def _rasterize_polygon(coords_xy: Sequence[Tuple[float, float]], width: int, height: int) -> np.ndarray:
    mask = Image.new("L", (width, height), 0)
    if len(coords_xy) >= 3:
        ImageDraw.Draw(mask).polygon(list(coords_xy), outline=1, fill=1)
    return np.asarray(mask, dtype=bool)


def polygon_raster_iou(
    coco_poly: Sequence[float],
    yolo_coords: Sequence[float],
    width: int,
    height: int,
) -> float:
    """Compute binary mask IoU between an absolute COCO polygon and normalized YOLO polygon."""
    if len(coco_poly) < 6 or len(yolo_coords) < 6 or width <= 0 or height <= 0:
        return 0.0
    coco_pts = [(float(coco_poly[i]), float(coco_poly[i + 1])) for i in range(0, len(coco_poly) - 1, 2)]
    yolo_pts = [
        (float(yolo_coords[i]) * width, float(yolo_coords[i + 1]) * height)
        for i in range(0, len(yolo_coords) - 1, 2)
    ]
    gt_mask = _rasterize_polygon(coco_pts, width, height)
    pred_mask = _rasterize_polygon(yolo_pts, width, height)
    union = int(np.logical_or(gt_mask, pred_mask).sum())
    if union == 0:
        return 0.0
    inter = int(np.logical_and(gt_mask, pred_mask).sum())
    return float(inter / union)


def _polygon_area(poly: Sequence[float]) -> float:
    xs = poly[0::2]
    ys = poly[1::2]
    if len(xs) < 3:
        return 0.0
    arr_x = np.asarray(xs, dtype=np.float64)
    arr_y = np.asarray(ys, dtype=np.float64)
    return 0.5 * float(abs(np.dot(arr_x, np.roll(arr_y, 1)) - np.dot(arr_y, np.roll(arr_x, 1))))


def _select_valid_polygon(segmentation: Any) -> List[float] | None:
    if not isinstance(segmentation, list) or not segmentation:
        return None
    candidates = [
        [float(v) for v in ring]
        for ring in segmentation
        if isinstance(ring, list) and len(ring) >= 6 and len(ring) % 2 == 0
    ]
    if not candidates:
        return None
    best = max(candidates, key=_polygon_area)
    if _polygon_area(best) <= 0.0:
        return None
    return best


def convert_cardd_coco_to_yolo_seg(
    coco_json: Path,
    images_dir: Path,
    out_labels_dir: Path,
) -> Dict[str, Any]:
    """Convert COCO polygon JSON to YOLO-seg .txt label files and audit rasterization IoU."""
    coco = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    out_labels_dir = Path(out_labels_dir)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    id_mapping = _build_category_id_mapping(coco.get("categories", []))
    images_by_id: Dict[int, Dict[str, Any]] = {
        int(img["id"]): img for img in coco.get("images", [])
    }

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {img_id: [] for img_id in images_by_id}
    for ann in coco.get("annotations", []):
        img_id = int(ann["image_id"])
        if img_id in anns_by_img:
            anns_by_img[img_id].append(ann)

    valid_polygons = 0
    skipped_degenerate = 0
    ious: List[float] = []

    for img_id, img_meta in images_by_id.items():
        file_name = str(img_meta["file_name"])
        width = int(img_meta.get("width", 0))
        height = int(img_meta.get("height", 0))
        if width <= 0 or height <= 0:
            img_path = Path(images_dir) / file_name
            with Image.open(img_path) as im:
                width, height = im.size

        lines: List[str] = []
        for ann in anns_by_img.get(img_id, []):
            if int(ann.get("iscrowd", 0)) == 1:
                skipped_degenerate += 1
                continue
            cat_id = int(ann["category_id"])
            if cat_id not in id_mapping:
                skipped_degenerate += 1
                continue
            poly = _select_valid_polygon(ann.get("segmentation"))
            if poly is None:
                skipped_degenerate += 1
                continue

            norm_coords: List[float] = []
            for idx, val in enumerate(poly):
                denom = float(width) if idx % 2 == 0 else float(height)
                norm_coords.append(min(max(val / denom, 0.0), 1.0))

            ious.append(polygon_raster_iou(poly, norm_coords, width, height))
            cls_id = id_mapping[cat_id]
            coord_str = " ".join(f"{v:.6f}" for v in norm_coords)
            lines.append(f"{cls_id} {coord_str}")
            valid_polygons += 1

        label_path = out_labels_dir / f"{Path(file_name).stem}.txt"
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    mean_iou = float(sum(ious) / len(ious)) if ious else 1.0
    return {
        "images_processed": len(images_by_id),
        "valid_polygons": valid_polygons,
        "skipped_degenerate": skipped_degenerate,
        "mean_raster_iou": mean_iou,
        "id_mapping": id_mapping,
    }


def link_images_for_yolo_split(src_images_dir: Path, dst_images_dir: Path) -> int:
    """Populate a real images/ directory via hardlinks (or copy fallback) so Ultralytics keeps sibling labels/."""
    import os
    import shutil

    src_dir = Path(src_images_dir)
    dst_dir = Path(dst_images_dir)
    if dst_dir.is_symlink():
        dst_dir.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    count = 0
    for src_file in sorted(src_dir.iterdir()):
        if not src_file.is_file() or src_file.suffix.lower() not in exts:
            continue
        dst_file = dst_dir / src_file.name
        if not dst_file.exists() and not dst_file.is_symlink():
            try:
                os.link(src_file, dst_file)
            except OSError:
                try:
                    dst_file.symlink_to(src_file.resolve())
                except OSError:
                    shutil.copy2(src_file, dst_file)
        count += 1
    return count


def download_kaggle_dataset_zip(
    dataset_slug: str,
    extract_dir: Path,
    force: bool = False,
) -> Path:
    """Stream-download a public Kaggle dataset ZIP directly via HTTP (works in non-interactive commits)."""
    import shutil
    import urllib.request
    import zipfile

    out_dir = Path(extract_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    slug_clean = dataset_slug.strip().strip("/")
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug_clean}"
    zip_path = out_dir.parent / f"._{out_dir.name}.zip"

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        print(f"Downloading public Kaggle archive: {url}")
        with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as fout:
            shutil.copyfileobj(resp, fout, length=8 * 1024 * 1024)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CarDD COCO polygons to YOLO-seg labels.")
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out-labels-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = convert_cardd_coco_to_yolo_seg(args.coco_json, args.images_dir, args.out_labels_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
