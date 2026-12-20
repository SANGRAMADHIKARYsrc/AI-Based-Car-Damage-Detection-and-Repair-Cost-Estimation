"""TDD tests for CDDM distant + close-up multi-view homography alignment and score fusion."""

import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.multiview.cddm_fusion import estimate_view_homography, fuse_multiview_predictions


def test_homography_recovers_known_perspective_shift():
    rng = np.random.default_rng(7)
    distant = rng.integers(0, 255, size=(320, 320, 3), dtype=np.uint8)
    # Add rich textured circles/squares so ORB finds many consistent keypoints
    for i in range(40):
        x = int(rng.integers(30, 290))
        y = int(rng.integers(30, 290))
        cv2.circle(distant, (x, y), int(rng.integers(4, 12)), (int(rng.integers(50, 255)), 180, 90), -1)

    M = np.float32([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]])
    closeup = cv2.warpPerspective(distant, M, (320, 320))

    res = estimate_view_homography(closeup, distant, min_inliers=12, min_inlier_ratio=0.25)
    assert res["accepted"] is True
    assert res["H"] is not None
    assert res["inliers"] >= 12


def test_homography_gate_rejects_blank_and_uses_score_fallback():
    blank_a = np.full((128, 128, 3), 120, dtype=np.uint8)
    blank_b = np.full((128, 128, 3), 140, dtype=np.uint8)
    res = estimate_view_homography(blank_a, blank_b, min_inliers=12)
    assert res["accepted"] is False
    assert res["H"] is None

    distant_preds = [{"bbox_xyxy": [20.0, 20.0, 60.0, 60.0], "score": 0.55, "label": 1}]
    closeup_preds = [{"bbox_xyxy": [10.0, 10.0, 100.0, 100.0], "score": 0.85, "label": 1}]

    fused = fuse_multiview_predictions(
        distant_preds=distant_preds,
        closeup_preds=closeup_preds,
        homography=None,
    )
    assert fused["fusion_mode"] == "score_fallback"
    assert fused["predictions"][0]["score"] > 0.55
    assert fused["predictions"][0]["label"] == 1
