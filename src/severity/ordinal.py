"""CORAL Ordinal Severity Classifier, Multimodal Mask Fusion, and Ordinal Metrics.

Implements Consistent Rank Logits (CORAL, Cao et al. 2020) for ordered
vehicle damage severity classes: 0 = minor < 1 = moderate < 2 = severe,
supporting lightweight + high-capacity Cloud GPU backbones and multimodal
visual + segmentation-mask fusion.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

SUPPORTED_SEVERITY_BACKBONES = (
    "resnet18",
    "efficientnet_b0",
    "efficientnet_v2_s",
    "convnext_tiny",
    "convnext_small",
    "swin_t",
)


def _build_vision_backbone(backbone_name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Instantiate torchvision visual feature extractor and return (module, out_dim)."""
    if backbone_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base = models.resnet18(weights=weights)
        in_features = base.fc.in_features
        base.fc = nn.Identity()
        return base, in_features

    if backbone_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        in_features = base.classifier[1].in_features
        base.classifier = nn.Identity()
        return base, in_features

    if backbone_name == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        base = models.efficientnet_v2_s(weights=weights)
        in_features = base.classifier[1].in_features
        base.classifier = nn.Identity()
        return base, in_features

    if backbone_name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        base = models.convnext_tiny(weights=weights)
        in_features = base.classifier[2].in_features
        base.classifier[2] = nn.Identity()
        return base, in_features

    if backbone_name == "convnext_small":
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        base = models.convnext_small(weights=weights)
        in_features = base.classifier[2].in_features
        base.classifier[2] = nn.Identity()
        return base, in_features

    if backbone_name == "swin_t":
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        base = models.swin_t(weights=weights)
        in_features = base.head.in_features
        base.head = nn.Identity()
        return base, in_features

    raise ValueError(
        f"Unsupported backbone: '{backbone_name}'. Choose from {SUPPORTED_SEVERITY_BACKBONES}"
    )


class CoralSeverityClassifier(nn.Module):
    """Ordinal severity classifier using shared linear feature weights + K-1 rank biases."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        num_classes: int = 3,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        hidden_dim: int = 128,
    ):
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.backbone, self.in_features = _build_vision_backbone(backbone_name, pretrained)

        self.feature_proj = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.coral_bias = nn.Parameter(
            torch.linspace(0.5, -0.5, steps=num_classes - 1, dtype=torch.float32)
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        shared_score = self.feature_proj(feats)  # (B, 1)
        logits = shared_score + self.coral_bias.unsqueeze(0)  # (B, K-1)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return coral_logits_to_probs(self.forward(x))


class MultimodalCoralSeverity(nn.Module):
    """Fuses crop vision embeddings with segmentation mask & geometric tabular cues under CORAL."""

    def __init__(
        self,
        backbone_name: str = "convnext_small",
        tab_dim: int = 6,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        vision_dim: int = 128,
        tab_hidden: int = 32,
    ):
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        self.backbone_name = backbone_name
        self.tab_dim = tab_dim
        self.num_classes = num_classes
        self.backbone, self.in_features = _build_vision_backbone(backbone_name, pretrained)

        self.vision_proj = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.in_features, vision_dim),
            nn.LayerNorm(vision_dim),
            nn.GELU(),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, tab_hidden),
            nn.LayerNorm(tab_hidden),
            nn.GELU(),
        )
        fused_dim = vision_dim + tab_hidden
        self.fusion_head = nn.Sequential(
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(fused_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1, bias=False),
        )
        self.coral_bias = nn.Parameter(
            torch.linspace(0.5, -0.5, steps=num_classes - 1, dtype=torch.float32)
        )

    def forward(self, image: torch.Tensor, tabular_feats: torch.Tensor) -> torch.Tensor:
        vis_emb = self.vision_proj(self.backbone(image))
        tab_emb = self.tab_proj(tabular_feats.float())
        fused = torch.cat([vis_emb, tab_emb], dim=-1)
        shared_score = self.fusion_head(fused)
        return shared_score + self.coral_bias.unsqueeze(0)

    def predict_proba(self, image: torch.Tensor, tabular_feats: torch.Tensor) -> torch.Tensor:
        return coral_logits_to_probs(self.forward(image, tabular_feats))


def coral_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute CORAL cumulative binary cross-entropy loss across K-1 rank boundaries."""
    num_boundaries = logits.size(1)
    levels = torch.zeros_like(logits)
    for k in range(num_boundaries):
        levels[:, k] = (targets > k).float()
    return F.binary_cross_entropy_with_logits(logits, levels)


def coral_logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """Convert K-1 CORAL logits into calibrated K-class probability distributions."""
    cum_probs = torch.sigmoid(logits)
    # Enforce non-increasing cumulative exceedance probabilities P(y > 0) >= P(y > 1) >= ...
    cum_probs = torch.cummin(cum_probs, dim=-1).values

    p_first = 1.0 - cum_probs[:, :1]
    p_last = cum_probs[:, -1:]
    if cum_probs.size(1) > 1:
        p_mid = cum_probs[:, :-1] - cum_probs[:, 1:]
        probs = torch.cat([p_first, p_mid, p_last], dim=-1)
    else:
        probs = torch.cat([p_first, p_last], dim=-1)

    probs = torch.clamp(probs, min=0.0)
    probs = probs / torch.clamp(probs.sum(dim=-1, keepdim=True), min=1e-8)
    return probs


def coral_logits_to_class(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Convert CORAL logits to discrete ordinal class indices via exceedance counting."""
    cum_probs = torch.cummin(torch.sigmoid(logits), dim=-1).values
    return torch.sum((cum_probs > threshold).long(), dim=-1)


def coral_probs_to_class(
    probs: torch.Tensor | np.ndarray,
    threshold: float = 0.5,
) -> torch.Tensor | np.ndarray:
    """Decode K-class ordinal probability vectors via cumulative threshold sum(P(y > k) > thr)."""
    if isinstance(probs, torch.Tensor):
        rev_cum = torch.cumsum(torch.flip(probs, dims=[-1]), dim=-1)
        cum_exceed = torch.flip(rev_cum, dims=[-1])[..., 1:]
        return torch.sum((cum_exceed > threshold).long(), dim=-1)

    arr = np.asarray(probs, dtype=np.float64)
    rev_cum = np.cumsum(arr[..., ::-1], axis=-1)
    cum_exceed = rev_cum[..., ::-1][..., 1:]
    return np.sum(cum_exceed > threshold, axis=-1).astype(np.int64)


def compute_ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard + ordinal classification metrics (QWK, Ordinal MAE, extreme rate)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    diffs = np.abs(yt - yp)

    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic"))
    ordinal_mae = float(np.mean(diffs))
    extreme_rate = float(np.mean(diffs >= 2))

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "qwk": round(qwk, 4),
        "ordinal_mae": round(ordinal_mae, 4),
        "extreme_error_rate": round(extreme_rate, 4),
    }
