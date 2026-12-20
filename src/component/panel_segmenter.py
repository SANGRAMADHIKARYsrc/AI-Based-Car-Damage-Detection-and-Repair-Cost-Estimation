"""Pixel-level damage-to-panel mask overlap assignment S(i, k) with spatial prior fallback."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_mask_panel_overlap(
    damage_mask: np.ndarray,
    panel_mask: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute S(i, k) = |M_i intersect P_k| / (|M_i| + eps) in [0, 1]."""
    dmg_bool = np.asarray(damage_mask, dtype=bool)
    pnl_bool = np.asarray(panel_mask, dtype=bool)
    if dmg_bool.shape != pnl_bool.shape:
        raise ValueError(
            f"Shape mismatch between damage_mask {dmg_bool.shape} and panel_mask {pnl_bool.shape}"
        )
    dmg_area = float(dmg_bool.sum())
    if dmg_area <= 0.0:
        return 0.0
    inter_area = float(np.logical_and(dmg_bool, pnl_bool).sum())
    return float(inter_area / (dmg_area + eps))


def assign_damage_to_panels(
    damage_masks: Sequence[np.ndarray],
    panel_masks: Dict[str, np.ndarray],
    damage_boxes: Optional[Sequence[Sequence[float]]] = None,
    damage_classes: Optional[Sequence[str]] = None,
    img_shape: Optional[Tuple[int, int]] = None,
    fallback_fn: Optional[Callable[[Sequence[float], str, Tuple[int, int]], Dict[str, Any]]] = None,
    min_overlap: float = 0.10,
    blend_overlap_thr: float = 0.15,
) -> List[Dict[str, Any]]:
    """Assign each damage mask to overlapping panel(s), falling back to spatial prior if needed."""
    results: List[Dict[str, Any]] = []
    for idx, d_mask in enumerate(damage_masks):
        overlaps: List[Tuple[str, float]] = []
        if panel_masks:
            for panel_name, p_mask in panel_masks.items():
                score = compute_mask_panel_overlap(d_mask, p_mask)
                if score > 0.0:
                    overlaps.append((panel_name, score))
            overlaps.sort(key=lambda item: item[1], reverse=True)

        if overlaps and overlaps[0][1] >= min_overlap:
            primary_panel, primary_score = overlaps[0]
            blended = [
                {"component": name, "overlap": round(score, 4)}
                for name, score in overlaps
                if score >= blend_overlap_thr
            ]
            if not blended:
                blended = [{"component": primary_panel, "overlap": round(primary_score, 4)}]
            results.append(
                {
                    "primary_component": primary_panel,
                    "confidence": round(primary_score, 4),
                    "method": "mask_panel_overlap",
                    "blended_panels": blended,
                    "candidates": [
                        {"component": name, "probability": round(score, 4)}
                        for name, score in overlaps[:4]
                    ],
                }
            )
            continue

        if fallback_fn is not None and damage_boxes is not None and img_shape is not None:
            dmg_cls = damage_classes[idx] if damage_classes is not None and idx < len(damage_classes) else "dent"
            res = dict(fallback_fn(damage_boxes[idx], dmg_cls, img_shape))
            res.setdefault("blended_panels", [{"component": res["primary_component"], "overlap": 1.0}])
            results.append(res)
        else:
            results.append(
                {
                    "primary_component": "unknown",
                    "confidence": 0.0,
                    "method": "unassigned",
                    "blended_panels": [],
                    "candidates": [],
                }
            )

    return results
