"""TDD tests for pixel-level damage-to-panel mask overlap assignment S(i, k)."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.component.identifier import assign_panels_by_mask_overlap
from src.component.panel_segmenter import assign_damage_to_panels, compute_mask_panel_overlap


def test_pixel_mask_overlap_beats_centroid_heuristic():
    h, w = 100, 100
    front_bumper_mask = np.zeros((h, w), dtype=bool)
    front_bumper_mask[50:90, 10:90] = True

    hood_mask = np.zeros((h, w), dtype=bool)
    hood_mask[10:50, 20:80] = True

    # Damage straddles lower hood & upper bumper, 80% inside front_bumper
    damage_mask = np.zeros((h, w), dtype=bool)
    damage_mask[48:58, 30:70] = True

    s_bumper = compute_mask_panel_overlap(damage_mask, front_bumper_mask)
    s_hood = compute_mask_panel_overlap(damage_mask, hood_mask)
    assert abs(s_bumper - 0.80) < 0.02
    assert abs(s_hood - 0.20) < 0.02

    assigned = assign_damage_to_panels(
        damage_masks=[damage_mask],
        panel_masks={"front_bumper": front_bumper_mask, "hood": hood_mask},
        min_overlap=0.10,
    )
    assert len(assigned) == 1
    assert assigned[0]["primary_component"] == "front_bumper"
    assert assigned[0]["method"] == "mask_panel_overlap"
    assert len(assigned[0]["blended_panels"]) == 2


def test_identifier_wrapper_falls_back_when_no_panel_masks():
    dmg = np.zeros((100, 100), dtype=bool)
    dmg[20:40, 20:40] = True
    out = assign_panels_by_mask_overlap(
        damage_masks=[dmg],
        panel_masks={},
        damage_boxes=[[20.0, 20.0, 40.0, 40.0]],
        damage_classes=["dent"],
        img_shape=(100, 100),
    )
    assert len(out) == 1
    assert out[0]["method"] == "spatial_affinity_fusion"
    assert "primary_component" in out[0]


def test_dual_annotator_agreement_and_downstream_cost_delta():
    from src.component.panel_segmenter import evaluate_panel_methods_and_agreement

    rows = [
        {"ground_truth_component": "front_bumper", "annotator_b_component": "front_bumper", "heuristic_pred": "rear_bumper", "mask_pred": "front_bumper", "ground_truth_side": "center", "annotator_b_side": "center", "severity_level": 1, "damage_area_ratio": 0.1},
        {"ground_truth_component": "door", "annotator_b_component": "door", "heuristic_pred": "door", "mask_pred": "door", "ground_truth_side": "left", "annotator_b_side": "left", "severity_level": 1, "damage_area_ratio": 0.15},
        {"ground_truth_component": "hood", "annotator_b_component": "front_bumper", "heuristic_pred": "hood", "mask_pred": "hood", "ground_truth_side": "center", "annotator_b_side": "center", "severity_level": 2, "damage_area_ratio": 0.25},
        {"ground_truth_component": "quarter_panel", "annotator_b_component": "quarter_panel", "heuristic_pred": "door", "mask_pred": "quarter_panel", "ground_truth_side": "right", "annotator_b_side": "right", "severity_level": 2, "damage_area_ratio": 0.2},
    ]
    res = evaluate_panel_methods_and_agreement(rows)
    assert abs(res["inter_annotator"]["component_agreement"] - 0.75) < 1e-6
    assert res["mask_overlap"]["macro_f1"] > res["heuristic"]["macro_f1"]
    assert res["mask_overlap"]["downstream_catalog_mae_inr"] < res["heuristic"]["downstream_catalog_mae_inr"]
