"""Official CDDM multi-view evaluation: single-view, score fusion, and homography-gated fusion."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.evaluate_coco_ap import (
    evaluate_coco_predictions,
    paired_bootstrap_coco_diff_ci,
)
from src.multiview.cddm_fusion import estimate_view_homography, fuse_multiview_predictions


def _decode_coco_rle(seg: Any, h: int, w: int) -> Optional[np.ndarray]:
    if seg is None:
        return None
    if isinstance(seg, dict) and "counts" in seg:
        return mask_util.decode(seg).astype(np.uint8)
    if isinstance(seg, list) and seg:
        rles = mask_util.frPyObjects(seg, h, w)
        return mask_util.decode(mask_util.merge(rles)).astype(np.uint8)
    return None


def _encode_binary_rle(mask: np.ndarray) -> Dict[str, Any]:
    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def _to_fusion_items(
    preds: Sequence[Dict[str, Any]],
    cat_id_to_idx: Dict[int, int],
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for p in preds:
        x, y, w, h = [float(v) for v in p["bbox"]]
        cid = int(p["category_id"])
        item: Dict[str, Any] = {
            "bbox_xyxy": [x, y, x + w, y + h],
            "score": float(p["score"]),
            "label": cat_id_to_idx.get(cid, cid - 1),
        }
        if "segmentation" in p:
            item["segmentation"] = p["segmentation"]
        items.append(item)
    return items


def _to_coco_entries(
    fused_preds: Sequence[Dict[str, Any]],
    distant_img_id: int,
    idx_to_cat_id: Dict[int, int],
    homography: Optional[np.ndarray],
    dist_w: int,
    dist_h: int,
    close_w: int,
    close_h: int,
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for det in fused_preds:
        x1, y1, x2, y2 = [float(v) for v in det["bbox_xyxy"]]
        x1c, y1c = min(max(x1, 0.0), float(dist_w)), min(max(y1, 0.0), float(dist_h))
        x2c, y2c = min(max(x2, 0.0), float(dist_w)), min(max(y2, 0.0), float(dist_h))
        w, h = max(x2c - x1c, 0.0), max(y2c - y1c, 0.0)
        if w <= 0.0 or h <= 0.0:
            continue
        lbl = int(det["label"])
        entry: Dict[str, Any] = {
            "image_id": int(distant_img_id),
            "category_id": idx_to_cat_id.get(lbl, lbl + 1),
            "bbox": [round(x1c, 2), round(y1c, 2), round(w, 2), round(h, 2)],
            "score": float(det["score"]),
        }
        if "segmentation" in det:
            seg = det["segmentation"]
            if det.get("view_source") == "closeup_warped" and homography is not None:
                bin_m = _decode_coco_rle(seg, close_h, close_w)
                if bin_m is not None:
                    warped_m = cv2.warpPerspective(
                        bin_m, homography, (dist_w, dist_h), flags=cv2.INTER_NEAREST
                    )
                    entry["segmentation"] = _encode_binary_rle(warped_m)
            else:
                entry["segmentation"] = seg
        entries.append(entry)
    return entries


def evaluate_cddm_multiview_predictions(
    distant_gt_json: Path,
    distant_preds_json: Path,
    closeup_preds_json: Path,
    pairs: Sequence[Dict[str, Any]],
    images_dir: Path,
    work_dir: Path,
    iou_type: str = "bbox",
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.25,
    iou_thr: float = 0.35,
    closeup_boost_alpha: float = 0.55,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare distant-only, score-fused, and confidence-gated homography fusion on CDDM."""
    gt = json.loads(Path(distant_gt_json).read_text(encoding="utf-8"))
    cats = sorted(gt.get("categories", []), key=lambda c: int(c["id"]))
    idx_to_cat_id = {i: int(c["id"]) for i, c in enumerate(cats)}
    cat_id_to_idx = {int(c["id"]): i for i, c in enumerate(cats)}
    img_meta_by_id = {int(im["id"]): im for im in gt.get("images", [])}

    dist_preds_raw = json.loads(Path(distant_preds_json).read_text(encoding="utf-8"))
    close_preds_raw = json.loads(Path(closeup_preds_json).read_text(encoding="utf-8"))

    dist_by_id: Dict[int, List[Dict[str, Any]]] = {}
    for p in dist_preds_raw:
        dist_by_id.setdefault(int(p["image_id"]), []).append(p)

    close_by_id: Dict[int, List[Dict[str, Any]]] = {}
    for p in close_preds_raw:
        close_by_id.setdefault(int(p["image_id"]), []).append(p)

    images_root = Path(images_dir)
    score_fused_coco: List[Dict[str, Any]] = []
    homography_coco: List[Dict[str, Any]] = []
    accepted_count = 0

    for pair in pairs:
        d_id = int(pair["distant_image_id"])
        c_id = int(pair["closeup_image_id"])
        d_meta = img_meta_by_id.get(d_id, {})
        d_file = str(pair.get("distant_file") or d_meta.get("file_name", ""))
        c_file = str(pair.get("closeup_file", ""))

        d_items = _to_fusion_items(dist_by_id.get(d_id, []), cat_id_to_idx)
        c_items = _to_fusion_items(close_by_id.get(c_id, []), cat_id_to_idx)

        d_path = images_root / d_file
        c_path = images_root / c_file
        with Image.open(d_path) as d_im:
            dist_rgb = np.asarray(d_im.convert("RGB"))
        with Image.open(c_path) as c_im:
            close_rgb = np.asarray(c_im.convert("RGB"))

        dist_h, dist_w = dist_rgb.shape[:2]
        close_h, close_w = close_rgb.shape[:2]

        # Score-level fusion baseline (no geometric warp)
        sf_res = fuse_multiview_predictions(
            distant_preds=d_items,
            closeup_preds=c_items,
            homography=None,
            iou_thr=iou_thr,
            closeup_boost_alpha=closeup_boost_alpha,
        )
        score_fused_coco.extend(
            _to_coco_entries(sf_res["predictions"], d_id, idx_to_cat_id, None, dist_w, dist_h, close_w, close_h)
        )

        # Confidence-gated homography fusion
        h_res = estimate_view_homography(
            close_rgb, dist_rgb, min_inliers=min_inliers, min_inlier_ratio=min_inlier_ratio
        )
        if h_res["accepted"] and h_res["H"] is not None:
            accepted_count += 1
        hf_res = fuse_multiview_predictions(
            distant_preds=d_items,
            closeup_preds=c_items,
            homography=h_res["H"],
            iou_thr=iou_thr,
            closeup_boost_alpha=closeup_boost_alpha,
        )
        homography_coco.extend(
            _to_coco_entries(
                hf_res["predictions"], d_id, idx_to_cat_id, h_res["H"], dist_w, dist_h, close_w, close_h
            )
        )

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_json = out_dir / "cddm_score_fused_preds.json"
    hf_json = out_dir / "cddm_homography_gated_preds.json"
    sf_json.write_text(json.dumps(score_fused_coco), encoding="utf-8")
    hf_json.write_text(json.dumps(homography_coco), encoding="utf-8")

    distant_metrics = evaluate_coco_predictions(distant_gt_json, distant_preds_json, iou_type=iou_type)
    score_fused_metrics = evaluate_coco_predictions(distant_gt_json, sf_json, iou_type=iou_type)
    homography_metrics = evaluate_coco_predictions(distant_gt_json, hf_json, iou_type=iou_type)
    paired_delta = paired_bootstrap_coco_diff_ci(
        gt_coco_json=distant_gt_json,
        baseline_pred_json=distant_preds_json,
        candidate_pred_json=hf_json,
        iou_type=iou_type,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    n_pairs = len(pairs)
    return {
        "num_pairs": n_pairs,
        "alignment_accepted_count": accepted_count,
        "homography_accept_rate": float(accepted_count / max(n_pairs, 1)),
        "modes": {
            "distant_only": distant_metrics,
            "score_fused": score_fused_metrics,
            "homography_gated": homography_metrics,
        },
        "paired_delta_vs_distant": paired_delta,
    }
