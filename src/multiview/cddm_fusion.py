"""CDDM distant + close-up homography verification and graceful score-fusion fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.classification.train_fp_verifier import compute_box_iou


def estimate_view_homography(
    closeup_rgb: np.ndarray,
    distant_rgb: np.ndarray,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.25,
    ratio_test: float = 0.75,
) -> Dict[str, Any]:
    """Estimate close-up -> distant view homography and gate against degenerate warps."""
    gray_c = cv2.cvtColor(closeup_rgb, cv2.COLOR_RGB2GRAY)
    gray_d = cv2.cvtColor(distant_rgb, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=2000)
    kp_c, des_c = orb.detectAndCompute(gray_c, None)
    kp_d, des_d = orb.detectAndCompute(gray_d, None)

    if des_c is None or des_d is None or len(kp_c) < min_inliers or len(kp_d) < min_inliers:
        return {"accepted": False, "H": None, "inliers": 0, "inlier_ratio": 0.0}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = matcher.knnMatch(des_c, des_d, k=2)
    good = [
        m[0]
        for m in raw_matches
        if len(m) == 2 and m[0].distance < ratio_test * m[1].distance
    ]

    if len(good) < min_inliers:
        return {"accepted": False, "H": None, "inliers": len(good), "inlier_ratio": 0.0}

    src_pts = np.float32([kp_c[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_d[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return {"accepted": False, "H": None, "inliers": 0, "inlier_ratio": 0.0}

    inliers = int(mask.ravel().sum())
    inlier_ratio = float(inliers / max(len(good), 1))
    det = float(np.linalg.det(H[:2, :2]))
    accepted = bool(
        inliers >= min_inliers
        and inlier_ratio >= min_inlier_ratio
        and 1e-2 <= abs(det) <= 100.0
    )
    return {
        "accepted": accepted,
        "H": H if accepted else None,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
    }


def _warp_box_xyxy(box: Sequence[float], H: np.ndarray) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    wx1, wy1 = warped[:, 0].min(), warped[:, 1].min()
    wx2, wy2 = warped[:, 0].max(), warped[:, 1].max()
    return [float(wx1), float(wy1), float(wx2), float(wy2)]


def fuse_multiview_predictions(
    distant_preds: Sequence[Dict[str, Any]],
    closeup_preds: Sequence[Dict[str, Any]],
    homography: Optional[np.ndarray] = None,
    iou_thr: float = 0.35,
    closeup_boost_alpha: float = 0.55,
) -> Dict[str, Any]:
    """Fuse distant + close-up view detections via homography or non-warped score fusion."""
    if homography is not None:
        warped_closeup = [
            {
                **p,
                "bbox_xyxy": _warp_box_xyxy(p["bbox_xyxy"], homography),
                "view_source": "closeup_warped",
            }
            for p in closeup_preds
        ]
        fused: List[Dict[str, Any]] = []
        used_c = set()
        for d in distant_preds:
            best_i = -1
            best_iou = 0.0
            for ci, c in enumerate(warped_closeup):
                if ci in used_c or int(c["label"]) != int(d["label"]):
                    continue
                iou = compute_box_iou(d["bbox_xyxy"], c["bbox_xyxy"])
                if iou >= iou_thr and iou > best_iou:
                    best_iou = iou
                    best_i = ci
            if best_i >= 0:
                used_c.add(best_i)
                c = warped_closeup[best_i]
                combined_score = min(
                    0.99,
                    1.0 - (1.0 - float(d["score"])) * (1.0 - closeup_boost_alpha * float(c["score"])),
                )
                fused.append(
                    {
                        "bbox_xyxy": list(d["bbox_xyxy"]),
                        "score": float(combined_score),
                        "label": int(d["label"]),
                        "view_source": "homography_matched",
                    }
                )
            else:
                fused.append({**d, "view_source": "distant_only"})

        for ci, c in enumerate(warped_closeup):
            if ci not in used_c:
                fused.append(c)

        return {"fusion_mode": "homography", "predictions": fused}

    # Non-warped score-level multi-view evidence fallback when homography is unreliable
    best_closeup_by_cls: Dict[int, float] = {}
    for c in closeup_preds:
        lbl = int(c["label"])
        best_closeup_by_cls[lbl] = max(best_closeup_by_cls.get(lbl, 0.0), float(c["score"]))

    fused_fallback: List[Dict[str, Any]] = []
    seen_labels = set()
    for d in distant_preds:
        lbl = int(d["label"])
        seen_labels.add(lbl)
        d_score = float(d["score"])
        c_score = best_closeup_by_cls.get(lbl, 0.0)
        boosted = min(0.99, 1.0 - (1.0 - d_score) * (1.0 - closeup_boost_alpha * c_score))
        fused_fallback.append(
            {
                **d,
                "score": float(boosted),
                "view_source": "score_fused" if c_score > 0.0 else "distant_only",
            }
        )

    for c in closeup_preds:
        lbl = int(c["label"])
        if lbl not in seen_labels and float(c["score"]) >= 0.50:
            fused_fallback.append({**c, "view_source": "closeup_only"})

    return {"fusion_mode": "score_fallback", "predictions": fused_fallback}
