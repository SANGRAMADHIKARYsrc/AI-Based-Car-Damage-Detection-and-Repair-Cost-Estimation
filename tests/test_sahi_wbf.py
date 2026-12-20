"""TDD tests for SAHI overlapping tile slicing and Weighted Boxes Fusion (WBF)."""

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.sahi_wbf_infer import (
    fuse_predictions_wbf,
    generate_tile_slices,
    run_sahi_wbf_on_image,
)


def test_generate_tile_slices_covers_full_image():
    slices = generate_tile_slices(width=1280, height=960, slice_size=640, overlap_ratio=0.25)
    assert len(slices) >= 4
    cov = np.zeros((960, 1280), dtype=np.uint8)
    for x1, y1, x2, y2 in slices:
        assert 0 <= x1 < x2 <= 1280
        assert 0 <= y1 < y2 <= 960
        cov[y1:y2, x1:x2] = 1
    assert cov.all(), "Slices must cover every pixel of the input image"


def test_fuse_predictions_wbf_merges_and_handles_empty():
    fused_b, fused_s, fused_l = fuse_predictions_wbf([], [], [])
    assert fused_b.shape == (0, 4)
    assert fused_s.shape == (0,)
    assert fused_l.shape == (0,)

    boxes_list = [
        [[0.10, 0.20, 0.40, 0.50]],
        [[0.11, 0.21, 0.41, 0.51]],
    ]
    scores_list = [[0.90], [0.80]]
    labels_list = [[2], [2]]
    out_b, out_s, out_l = fuse_predictions_wbf(
        boxes_list,
        scores_list,
        labels_list,
        weights=[1.0, 1.0],
        iou_thr=0.55,
    )
    assert len(out_b) == 1
    assert int(out_l[0]) == 2
    assert 0.80 <= float(out_s[0]) <= 0.90


def test_run_sahi_wbf_on_image_lifts_tile_coordinates():
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    # Global synthetic target box strictly inside lower-right quadrant
    gt_box = (700.0, 700.0, 760.0, 750.0)

    def mock_tile_predict(
        crop_rgb: np.ndarray,
        slice_box: tuple[int, int, int, int],
    ) -> List[Dict[str, Any]]:
        sx1, sy1, sx2, sy2 = slice_box
        ix1 = max(sx1, gt_box[0])
        iy1 = max(sy1, gt_box[1])
        ix2 = min(sx2, gt_box[2])
        iy2 = min(sy2, gt_box[3])
        if ix2 > ix1 + 10 and iy2 > iy1 + 10:
            return [
                {
                    "bbox_xyxy": [ix1 - sx1, iy1 - sy1, ix2 - sx1, iy2 - sy1],
                    "score": 0.88,
                    "label": 1,
                }
            ]
        return []

    fused = run_sahi_wbf_on_image(
        image_rgb=img,
        predict_fns=[mock_tile_predict],
        slice_size=640,
        overlap_ratio=0.3,
        include_full_view=True,
        iou_thr=0.5,
    )
    assert len(fused) == 1
    bx1, by1, bx2, by2 = fused[0]["bbox_xyxy"]
    assert abs(bx1 - 700.0) <= 2.0
    assert abs(by1 - 700.0) <= 2.0
    assert abs(bx2 - 760.0) <= 2.0
    assert abs(by2 - 750.0) <= 2.0
    assert fused[0]["label"] == 1
