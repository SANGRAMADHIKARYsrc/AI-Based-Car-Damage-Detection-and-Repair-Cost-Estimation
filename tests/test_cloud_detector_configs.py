"""TDD tests for custom Phase B P2-seg YAML configs and Albumentations trainer utilities."""

import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.train_cloud_detector import (
    apply_phase_b_augmentations,
    build_phase_b_augmentations,
    build_scaled_model_yaml,
)


def test_p2_seg_configs_instantiate_and_predict_dummy_image():
    from ultralytics import YOLO

    dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
    for rel_path in [
        "configs/phase_b/yolo11_seg_p2.yaml",
        "configs/phase_b/yolo26_seg_p2.yaml",
    ]:
        cfg_path = REPO_ROOT / rel_path
        assert cfg_path.exists(), f"Missing config: {cfg_path}"
        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert parsed["nc"] == 6

        model = YOLO(str(cfg_path))
        preds = model.predict(dummy_img, imgsz=256, verbose=False)
        assert len(preds) == 1
        assert preds[0].orig_shape == (256, 256)

        import torch

        model.model.eval()
        with torch.no_grad():
            raw_out = model.model(torch.zeros(1, 3, 256, 256))
        # Ultralytics SegmentationValidator hardcodes imgsz = 4 * proto.shape[2:], so proto must be imgsz // 4 (64x64)
        proto = raw_out[0][1] if isinstance(raw_out[0], tuple) else raw_out[1]
        assert tuple(proto.shape[2:]) == (64, 64), (
            f"{rel_path} proto shape {tuple(proto.shape[2:])} breaks Ultralytics imgsz//4=(64, 64) mask scaling"
        )


def test_scaled_yaml_and_phase_b_augmentations(tmp_path: Path):
    base_cfg = REPO_ROOT / "configs/phase_b/yolo26_seg_p2.yaml"
    scaled_path = build_scaled_model_yaml(base_cfg, scale="m", out_dir=tmp_path)
    assert "yolo26m" in scaled_path.name
    assert scaled_path.exists()

    transforms = build_phase_b_augmentations(p=1.0)
    assert len(transforms) >= 2

    img = np.full((256, 256, 3), 128, dtype=np.uint8)
    aug_res = apply_phase_b_augmentations(
        image_rgb=img,
        bboxes=[[20.0, 20.0, 100.0, 100.0]],
        category_ids=[1],
        p=1.0,
    )
    assert aug_res["image"].shape == (256, 256, 3)
    assert aug_res["image"].dtype == np.uint8
    assert len(aug_res["bboxes"]) == 1
    assert aug_res["category_ids"] == [1]


def test_run_completion_marker_lifecycle(tmp_path: Path):
    from src.detection.train_cloud_detector import is_run_complete, mark_run_complete

    run_dir = tmp_path / "yolo26m_seg_p2_1024"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "best.pt").write_bytes(b"partial")
    assert is_run_complete(run_dir) is False

    mark_run_complete(run_dir)
    assert is_run_complete(run_dir) is True


def test_scaled_yaml_stored_outside_run_dir_for_ddp_safety(tmp_path: Path, monkeypatch):
    import shutil
    import ultralytics
    from src.detection.train_cloud_detector import train_cloud_detector

    captured = {}

    class _DummyYOLO:
        def __init__(self, spec):
            captured["model_spec"] = Path(spec)

        def load(self, _pretrained):
            return self

        def train(self, **kwargs):
            # Simulate Ultralytics DDP generate_ddp_command deleting save_dir before worker spawn
            run_dir = Path(kwargs["project"]) / kwargs["name"]
            run_dir.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(run_dir)
            assert captured["model_spec"].exists(), "Scaled YAML was deleted inside run_dir!"
            (run_dir / "weights").mkdir(parents=True, exist_ok=True)
            (run_dir / "weights" / "best.pt").write_bytes(b"ok")
            return type("Res", (), {"save_dir": str(run_dir)})()

    monkeypatch.setattr(ultralytics, "YOLO", _DummyYOLO)
    proj_dir = tmp_path / "proj"
    train_cloud_detector(
        model_spec=str(REPO_ROOT / "configs/phase_b/yolo26_seg_p2.yaml"),
        scale="s",
        data_yaml=tmp_path / "data.yaml",
        project_dir=proj_dir,
        run_name="yolo26s_seg_p2v2_1024",
    )
    run_dir = proj_dir / "yolo26s_seg_p2v2_1024"
    assert run_dir not in captured["model_spec"].parents
