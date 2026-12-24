"""TDD tests for CORAL ordinal severity, image quality gate, and zero-detection abstention."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.severity.assessor import VehicleSeverityAssessor, assess_image_quality
from src.severity.ordinal import (
    CoralSeverityClassifier,
    compute_ordinal_metrics,
    coral_logits_to_class,
    coral_logits_to_probs,
    coral_loss,
)


def test_coral_forward_and_probabilities():
    model = CoralSeverityClassifier(backbone_name="resnet18", num_classes=3, pretrained=False)
    x = torch.randn(4, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (4, 2)

    probs = coral_logits_to_probs(logits)
    assert probs.shape == (4, 3)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    preds = coral_logits_to_class(logits)
    assert preds.shape == (4,)
    assert torch.all((preds >= 0) & (preds <= 2))


def test_coral_loss_finite_and_backward():
    model = CoralSeverityClassifier(backbone_name="resnet18", num_classes=3, pretrained=False)
    x = torch.randn(6, 3, 224, 224)
    targets = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)

    logits = model(x)
    loss = coral_loss(logits, targets)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()


def test_ordinal_metrics_penalize_extreme_errors():
    y_true = np.array([0, 1, 2, 0, 2])
    y_adjacent = np.array([1, 1, 1, 0, 2])
    y_extreme = np.array([2, 1, 0, 0, 2])

    m_adj = compute_ordinal_metrics(y_true, y_adjacent)
    m_ext = compute_ordinal_metrics(y_true, y_extreme)

    assert m_adj["extreme_error_rate"] == 0.0
    assert m_ext["extreme_error_rate"] > m_adj["extreme_error_rate"]
    assert m_adj["ordinal_mae"] < m_ext["ordinal_mae"]
    assert m_adj["qwk"] > m_ext["qwk"]


def test_image_quality_gate_and_zero_detection_abstention():
    # Uniform black / ultra-blurry image should fail quality check
    dark_blur = np.zeros((224, 224, 3), dtype=np.uint8)
    q_bad = assess_image_quality(dark_blur)
    assert q_bad["quality_ok"] is False

    # Textured high-contrast normal-brightness image should pass
    rng = np.random.default_rng(7)
    sharp_img = rng.integers(60, 200, size=(224, 224, 3), dtype=np.uint8)
    q_ok = assess_image_quality(sharp_img)
    assert q_ok["quality_ok"] is True

    assessor = VehicleSeverityAssessor(model_weights=None, device="cpu")
    res_empty = assessor.assess_vehicle_damage([], abstain_on_zero_detections=True)
    assert res_empty["abstain_for_review"] is True
    assert res_empty["severity_status"] == "abstain_no_detections"
    assert res_empty["overall_severity_grade"] == "unknown"


def test_coral_probs_to_class_preserves_moderate_and_matches_logit_threshold():
    from src.severity.ordinal import coral_probs_to_class

    # Probability vector where argmax gives 0 (0.40) or 2 (0.35), but cumulative rank thresholding gives 1 (moderate):
    # P(y > 0) = 0.25 + 0.35 = 0.60 > 0.5, P(y > 1) = 0.35 <= 0.5
    probs_np = np.array([[0.40, 0.25, 0.35], [0.75, 0.20, 0.05], [0.10, 0.30, 0.60]], dtype=np.float32)
    preds = coral_probs_to_class(probs_np, threshold=0.5)
    assert preds.tolist() == [1, 0, 2]

    # Must exactly match coral_logits_to_class on random CORAL logits
    logits = torch.randn(32, 2)
    probs_t = coral_logits_to_probs(logits)
    assert torch.equal(coral_probs_to_class(probs_t), coral_logits_to_class(logits))
