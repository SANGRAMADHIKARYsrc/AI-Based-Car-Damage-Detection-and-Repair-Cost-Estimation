"""SAHI overlapping tile slicing + Weighted Boxes Fusion (WBF) for micro-defect recall."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ensemble_boxes import weighted_boxes_fusion

TilePredictFn = Callable[[np.ndarray, Tuple[int, int, int, int]], List[Dict[str, Any]]]


def _axis_starts(length: int, window: int, step: int) -> List[int]:
    if length <= window:
        return [0]
    starts = list(range(0, max(length - window, 0) + 1, step))
    last = length - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def generate_tile_slices(
    width: int,
    height: int,
    slice_size: int = 640,
    overlap_ratio: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """Compute overlapping (x1, y1, x2, y2) tiles covering 100% of an image."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size ({width}, {height})")
    tile_w = min(slice_size, width)
    tile_h = min(slice_size, height)
    step_x = max(1, int(round(tile_w * (1.0 - overlap_ratio))))
    step_y = max(1, int(round(tile_h * (1.0 - overlap_ratio))))

    xs = _axis_starts(width, tile_w, step_x)
    ys = _axis_starts(height, tile_h, step_y)
    return [(x, y, min(x + tile_w, width), min(y + tile_h, height)) for y in ys for x in xs]


def _clip_unit_box(box: Sequence[float]) -> List[float] | None:
    x1 = float(np.clip(box[0], 0.0, 1.0))
    y1 = float(np.clip(box[1], 0.0, 1.0))
    x2 = float(np.clip(box[2], 0.0, 1.0))
    y2 = float(np.clip(box[3], 0.0, 1.0))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def fuse_predictions_wbf(
    boxes_list: Sequence[Sequence[Sequence[float]]],
    scores_list: Sequence[Sequence[float]],
    labels_list: Sequence[Sequence[int]],
    weights: Optional[Sequence[float]] = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Weighted Boxes Fusion safely on normalized [0, 1] box predictions."""
    clean_boxes: List[List[List[float]]] = []
    clean_scores: List[List[float]] = []
    clean_labels: List[List[int]] = []
    clean_weights: List[float] = []

    for idx, (b_seq, s_seq, l_seq) in enumerate(zip(boxes_list, scores_list, labels_list)):
        mb, ms, ml = [], [], []
        for box, score, lbl in zip(b_seq, s_seq, l_seq):
            clipped = _clip_unit_box(box)
            if clipped is not None:
                mb.append(clipped)
                ms.append(float(score))
                ml.append(int(lbl))
        if mb:
            clean_boxes.append(mb)
            clean_scores.append(ms)
            clean_labels.append(ml)
            clean_weights.append(float(weights[idx]) if weights is not None else 1.0)

    if not clean_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    fused_b, fused_s, fused_l = weighted_boxes_fusion(
        clean_boxes,
        clean_scores,
        clean_labels,
        weights=clean_weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
    )
    return (
        np.asarray(fused_b, dtype=np.float32),
        np.asarray(fused_s, dtype=np.float32),
        np.asarray(fused_l, dtype=np.int64),
    )


def run_sahi_wbf_on_image(
    image_rgb: np.ndarray,
    predict_fns: Sequence[TilePredictFn],
    slice_size: int = 640,
    overlap_ratio: float = 0.25,
    include_full_view: bool = True,
    weights: Optional[Sequence[float]] = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
) -> List[Dict[str, Any]]:
    """Run sliced + full-image inference across one or more models and merge with WBF."""
    h, w = image_rgb.shape[:2]
    windows: List[Tuple[int, int, int, int]] = []
    if include_full_view:
        windows.append((0, 0, w, h))
    windows.extend(generate_tile_slices(w, h, slice_size=slice_size, overlap_ratio=overlap_ratio))

    per_source_boxes: List[List[List[float]]] = []
    per_source_scores: List[List[float]] = []
    per_source_labels: List[List[int]] = []
    source_weights: List[float] = []

    for model_idx, predict_fn in enumerate(predict_fns):
        m_weight = float(weights[model_idx]) if weights is not None else 1.0
        for sx1, sy1, sx2, sy2 in windows:
            crop = image_rgb[sy1:sy2, sx1:sx2]
            tile_preds = predict_fn(crop, (sx1, sy1, sx2, sy2))
            if not tile_preds:
                continue
            b_list, s_list, l_list = [], [], []
            for pred in tile_preds:
                bx1, by1, bx2, by2 = pred["bbox_xyxy"]
                b_list.append(
                    [
                        (bx1 + sx1) / w,
                        (by1 + sy1) / h,
                        (bx2 + sx1) / w,
                        (by2 + sy1) / h,
                    ]
                )
                s_list.append(float(pred["score"]))
                l_list.append(int(pred["label"]))
            per_source_boxes.append(b_list)
            per_source_scores.append(s_list)
            per_source_labels.append(l_list)
            source_weights.append(m_weight)

    fused_b, fused_s, fused_l = fuse_predictions_wbf(
        per_source_boxes,
        per_source_scores,
        per_source_labels,
        weights=source_weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
    )

    outputs: List[Dict[str, Any]] = []
    for box, score, label in zip(fused_b, fused_s, fused_l):
        outputs.append(
            {
                "bbox_xyxy": [
                    float(box[0] * w),
                    float(box[1] * h),
                    float(box[2] * w),
                    float(box[3] * h),
                ],
                "score": float(score),
                "label": int(label),
            }
        )
    return outputs


def build_ultralytics_predict_fn(
    model_weights: str | Path,
    imgsz: int = 1024,
    conf: float = 0.001,
    device: str | None = None,
) -> TilePredictFn:
    """Wrap an Ultralytics YOLO/RT-DETR model as a tile predictor for SAHI+WBF."""
    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(str(model_weights))

    def _predict(crop_rgb: np.ndarray, _slice_box: Tuple[int, int, int, int]) -> List[Dict[str, Any]]:
        inp = Image.fromarray(crop_rgb.astype(np.uint8)) if isinstance(crop_rgb, np.ndarray) else crop_rgb
        results = model.predict(inp, imgsz=imgsz, conf=conf, device=device, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        labels = boxes.cls.cpu().numpy().astype(int)
        return [
            {
                "bbox_xyxy": [float(v) for v in b],
                "score": float(s),
                "label": int(lbl),
            }
            for b, s, lbl in zip(xyxy, scores, labels)
        ]

    return _predict
