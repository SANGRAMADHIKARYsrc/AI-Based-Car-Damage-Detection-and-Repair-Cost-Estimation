"""Cloud GPU detector/segmentation trainer (YOLO26-seg-P2, YOLO11-seg-P2, RT-DETR-L) & COCO exporter."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import albumentations as A
import numpy as np
from pycocotools import mask as mask_util

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VALID_SCALES = {"n", "s", "m", "l", "x"}


def build_scaled_model_yaml(base_cfg: Path, scale: str, out_dir: Path) -> Path:
    """Create a filename-scaled copy of a YOLO YAML so Ultralytics resolves the requested scale."""
    scale_low = scale.lower()
    if scale_low not in VALID_SCALES:
        raise ValueError(f"Unsupported YOLO scale '{scale}'. Choose from {sorted(VALID_SCALES)}")

    base_path = Path(base_cfg)
    stem = base_path.stem
    match = re.match(r"^(yolo\d+)([nsmlx])?(.*)$", stem)
    if match:
        new_stem = f"{match.group(1)}{scale_low}{match.group(3)}"
    else:
        new_stem = f"{stem}_{scale_low}"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{new_stem}.yaml"
    target.write_text(base_path.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def build_phase_b_augmentations(p: float = 0.25) -> List[Any]:
    """Albumentations transforms targeting automotive glare, paint reflections, and motion blur."""
    blur_p = min(max(p * 0.7, 0.0), 1.0)
    return [
        A.HorizontalFlip(p=min(0.5, p)),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=p),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.04, p=p),
        A.MotionBlur(blur_limit=(3, 7), p=blur_p),
        A.RandomSunFlare(flare_roi=(0.0, 0.0, 1.0, 0.5), src_radius=120, p=blur_p),
    ]


def apply_phase_b_augmentations(
    image_rgb: np.ndarray,
    bboxes: Optional[Sequence[Sequence[float]]] = None,
    category_ids: Optional[Sequence[int]] = None,
    p: float = 0.25,
) -> Dict[str, Any]:
    """Apply Phase B glare/blur Albumentations pipeline cleanly to an RGB image + optional xyxy boxes."""
    transforms = build_phase_b_augmentations(p=p)
    if bboxes is not None:
        pipe = A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["category_ids"],
                clip=True,
            ),
        )
        return pipe(
            image=image_rgb,
            bboxes=list(bboxes),
            category_ids=list(category_ids if category_ids is not None else []),
        )
    pipe = A.Compose(transforms)
    return pipe(image=image_rgb)


def _encode_mask_rle(binary_mask: np.ndarray) -> Dict[str, Any]:
    fortran_mask = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_util.encode(fortran_mask)
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def export_yolo_coco_predictions(
    model_weights: str | Path,
    images_dir: Path,
    coco_gt_json: Path,
    out_pred_json: Path,
    imgsz: int = 1024,
    conf: float = 0.001,
    iou: float = 0.70,
    device: str | None = None,
) -> Path:
    """Run Ultralytics model inference on a COCO split and serialize predictions for COCOeval."""
    from ultralytics import YOLO

    coco_gt = json.loads(Path(coco_gt_json).read_text(encoding="utf-8"))
    cats = sorted(coco_gt.get("categories", []), key=lambda c: int(c["id"]))
    cls_idx_to_cat_id = {idx: int(cat["id"]) for idx, cat in enumerate(cats)}
    file_to_meta = {str(img["file_name"]): img for img in coco_gt.get("images", [])}

    model = YOLO(str(model_weights))
    preds_coco: List[Dict[str, Any]] = []
    images_root = Path(images_dir)

    for file_name, img_meta in file_to_meta.items():
        img_path = images_root / file_name
        if not img_path.exists():
            continue
        results = model.predict(
            str(img_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
        )
        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        masks_data = (
            res.masks.data.cpu().numpy()
            if getattr(res, "masks", None) is not None and res.masks is not None
            else None
        )

        orig_h, orig_w = int(img_meta["height"]), int(img_meta["width"])
        for idx, (box, score, cls_id) in enumerate(zip(xyxy, confs, classes)):
            cat_id = cls_idx_to_cat_id.get(int(cls_id), int(cls_id) + 1)
            x1, y1, x2, y2 = [float(v) for v in box]
            entry: Dict[str, Any] = {
                "image_id": int(img_meta["id"]),
                "category_id": cat_id,
                "bbox": [round(x1, 2), round(y1, 2), round(max(x2 - x1, 0.0), 2), round(max(y2 - y1, 0.0), 2)],
                "score": float(score),
            }
            if masks_data is not None and idx < len(masks_data):
                mask_bin = (masks_data[idx] > 0.5).astype(np.uint8)
                if mask_bin.shape != (orig_h, orig_w):
                    import cv2

                    mask_bin = cv2.resize(mask_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                entry["segmentation"] = _encode_mask_rle(mask_bin)
            preds_coco.append(entry)

    out_path = Path(out_pred_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(preds_coco), encoding="utf-8")
    return out_path


def train_cloud_detector(
    model_spec: str,
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
    scale: str | None = None,
    pretrained: str | None = None,
    imgsz: int = 1024,
    epochs: int = 120,
    batch: int = 16,
    patience: int = 25,
    seed: int = 42,
    device: str | None = None,
    use_albumentations: bool = True,
    copy_paste: float = 0.0,
    cls_weight: float | None = None,
) -> Dict[str, Any]:
    """Train YOLO26-seg-P2, YOLO11-seg-P2, or RT-DETR-L on cloud GPU with resume & reproducibility."""
    from ultralytics import YOLO

    run_dir = Path(project_dir) / run_name
    if is_run_complete(run_dir):
        print(f"Run already complete, skipping: {run_dir}")
        return {
            "save_dir": str(run_dir),
            "model_spec": model_spec,
            "pretrained": pretrained,
            "status": "skipped_complete",
        }

    last_pt = run_dir / "weights" / "last.pt"
    if last_pt.exists():
        print(f"Resuming interrupted run from: {last_pt}")
        try:
            results = YOLO(str(last_pt)).train(resume=True, data=str(data_yaml))
            mark_run_complete(run_dir)
            return {
                "save_dir": str(getattr(results, "save_dir", run_dir)),
                "model_spec": str(last_pt),
                "pretrained": pretrained,
                "status": "resumed_complete",
            }
        except Exception as exc:
            if "finished" in str(exc).lower() and (run_dir / "weights" / "best.pt").exists():
                mark_run_complete(run_dir)
                return {
                    "save_dir": str(run_dir),
                    "model_spec": str(last_pt),
                    "pretrained": pretrained,
                    "status": "already_finished",
                }
            print(f"Resume fallback to fresh start ({exc})")

    spec_path = Path(model_spec)
    if scale and spec_path.suffix == ".yaml" and spec_path.exists():
        # Store scaled YAML outside run_dir so Ultralytics DDP shutil.rmtree(save_dir) never deletes it
        scaled_cfg_dir = Path(project_dir) / "_scaled_configs" / run_name
        spec_path = build_scaled_model_yaml(spec_path, scale=scale, out_dir=scaled_cfg_dir)
        model_spec = str(spec_path)

    model = YOLO(model_spec)
    if pretrained:
        model = model.load(pretrained)

    train_kwargs: Dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "nbs": 64,
        "patience": patience,
        "save_period": 10,
        "workers": 2,
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "cos_lr": True,
        "close_mosaic": 15,
        "seed": seed,
        "deterministic": True,
        "amp": True,
    }
    if device is not None:
        train_kwargs["device"] = device
        if "," in str(device):
            os.environ.setdefault("NCCL_P2P_DISABLE", "1")
            os.environ.setdefault("NCCL_IB_DISABLE", "1")
    if use_albumentations:
        train_kwargs["augmentations"] = build_phase_b_augmentations(p=0.25)
    if copy_paste > 0.0:
        train_kwargs["copy_paste"] = float(copy_paste)
    if cls_weight is not None:
        train_kwargs["cls"] = float(cls_weight)

    results = model.train(**train_kwargs)
    mark_run_complete(run_dir)
    return {
        "save_dir": str(getattr(results, "save_dir", run_dir)),
        "model_spec": model_spec,
        "pretrained": pretrained,
        "status": "trained_complete",
    }


def is_run_complete(run_dir: Path) -> bool:
    """Return True only when training finished cleanly and best.pt exists."""
    rdir = Path(run_dir)
    return (rdir / ".training_complete").exists() and (rdir / "weights" / "best.pt").exists()


def mark_run_complete(run_dir: Path) -> Path:
    """Write completion marker once Ultralytics training exits cleanly."""
    marker = Path(run_dir) / ".training_complete"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("done\n", encoding="utf-8")
    return marker


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase B Cloud GPU detector trainer.")
    parser.add_argument("--model", required=True, help="YAML config path or pretrained .pt weight")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("models/phase_b/detection"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--scale", default=None, choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    out = train_cloud_detector(
        model_spec=args.model,
        data_yaml=args.data,
        project_dir=args.project,
        run_name=args.name,
        scale=args.scale,
        pretrained=args.pretrained,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
