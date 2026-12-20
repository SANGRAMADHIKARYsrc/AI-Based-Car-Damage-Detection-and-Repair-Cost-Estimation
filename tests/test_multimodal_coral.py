"""TDD tests for 384px ConvNeXt-Small/Swin-T CORAL and Multimodal Mask-Fusion CORAL severity."""

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.severity.dataset import get_severity_transforms
from src.severity.ordinal import (
    CoralSeverityClassifier,
    MultimodalCoralSeverity,
    coral_logits_to_class,
    coral_logits_to_probs,
    coral_loss,
)


def test_phase_b_backbones_and_384_randaugment_transforms():
    for backbone in ["convnext_small", "swin_t", "efficientnet_v2_s"]:
        model = CoralSeverityClassifier(
            backbone_name=backbone,
            num_classes=3,
            pretrained=False,
        )
        x = torch.randn(2, 3, 384 if backbone in {"convnext_small", "swin_t"} else 224, 384 if backbone in {"convnext_small", "swin_t"} else 224)
        logits = model(x)
        assert logits.shape == (2, 2)
        probs = coral_logits_to_probs(logits)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-4)

    tf_train = get_severity_transforms(img_size=384, is_train=True, use_randaugment=True)
    tf_val = get_severity_transforms(img_size=384, is_train=False)
    from PIL import Image

    dummy_pil = Image.new("RGB", (400, 300), color=(110, 120, 130))
    out_tr = tf_train(dummy_pil)
    out_va = tf_val(dummy_pil)
    assert out_tr.shape == (3, 384, 384)
    assert out_va.shape == (3, 384, 384)


def test_multimodal_coral_fuses_visual_and_mask_tabular_features():
    model = MultimodalCoralSeverity(
        backbone_name="convnext_tiny",
        tab_dim=6,
        num_classes=3,
        pretrained=False,
    )
    img = torch.randn(4, 3, 224, 224)
    tab = torch.tensor(
        [
            [0.02, 0.4, 0.9, 1.0, 0.0, 1.0],
            [0.35, 0.8, 0.7, 0.0, 1.0, 3.0],
            [0.10, 0.5, 0.8, 1.0, 0.0, 1.0],
            [0.50, 0.9, 0.9, 0.0, 0.0, 2.0],
        ],
        dtype=torch.float32,
    )
    logits = model(img, tab)
    assert logits.shape == (4, 2)
    loss = coral_loss(logits, torch.tensor([0, 2, 1, 2], dtype=torch.long))
    assert float(loss.item()) > 0.0
    preds = coral_logits_to_class(logits)
    assert preds.shape == (4,)


def test_severity_dataset_normalizes_windows_backslashes(tmp_path: Path):
    import pandas as pd
    from PIL import Image
    from src.severity.dataset import SeverityDataset

    sub = tmp_path / "data3a" / "minor"
    sub.mkdir(parents=True)
    Image.new("RGB", (64, 64), color=(90, 90, 90)).save(sub / "sample.jpg")

    df = pd.DataFrame(
        [
            {
                "relative_path": r"data3a\minor\sample.jpg",
                "severity_class_id": 0,
                "split_stratified": "train",
            }
        ]
    )
    ds = SeverityDataset(
        df,
        split="train",
        transform=get_severity_transforms(img_size=384, is_train=False),
        project_root=tmp_path,
    )
    img_t, lbl = ds[0]
    assert img_t.shape == (3, 384, 384)
    assert lbl == 0


def test_differential_lr_param_groups_and_scheduler():
    from src.severity.train_severity import build_optimizer_param_groups, build_warmup_cosine_scheduler

    model = CoralSeverityClassifier(backbone_name="convnext_tiny", num_classes=3, pretrained=False)
    groups = build_optimizer_param_groups(model, lr=2e-4, backbone_lr_mult=0.2, weight_decay=0.02)
    assert len(groups) == 2
    assert abs(groups[0]["lr"] - 4e-5) < 1e-9
    assert abs(groups[1]["lr"] - 2e-4) < 1e-9
    assert groups[0]["weight_decay"] == 0.02

    opt = torch.optim.AdamW(groups)
    sched = build_warmup_cosine_scheduler(opt, total_epochs=20, warmup_epochs=3, base_lr=2e-4)
    opt.step()
    sched.step()
    assert opt.param_groups[1]["lr"] > 0.0
