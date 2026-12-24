"""TDD tests for automated JSON -> LaTeX benchmark table compiler."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiments.compile_benchmark_tables import compile_phase_b_benchmark_tables


def test_compile_benchmark_tables_generates_summary_and_latex(tmp_path: Path):
    eval_dir = REPO_ROOT / "evaluation"
    reports_dir = tmp_path / "phase_b_reports"
    reports_dir.mkdir()

    # Mock a Phase B Drive detection report + severity ensemble report alongside real Phase A eval_dir
    det_summary = {
        "single_models": {
            "yolo26s_seg_p2v2_800": {
                "bbox": {"AP": 0.612, "AP50": 0.794, "AP_S": 0.382, "per_class_AP": {"crack": 0.312}},
                "segm": {"AP": 0.578, "AP50": 0.781, "AP_S": 0.341, "per_class_AP": {"crack": 0.289}},
            }
        },
        "ensemble": {},
    }
    (reports_dir / "cardd_detection_summary.json").write_text(json.dumps(det_summary), encoding="utf-8")

    sev_ens = {
        "model": "convnext_small_tta",
        "test": {
            "accuracy": 0.7959,
            "balanced_accuracy": 0.7950,
            "macro_f1": 0.7878,
            "qwk": 0.8227,
            "ordinal_mae": 0.2204,
            "extreme_error_rate": 0.0163,
        },
    }
    (reports_dir / "phase_b_severity_ensemble_test.json").write_text(json.dumps(sev_ens), encoding="utf-8")

    out_dir = tmp_path / "compiled"
    result = compile_phase_b_benchmark_tables(
        evaluation_dir=eval_dir,
        phase_b_reports_dir=reports_dir,
        out_dir=out_dir,
    )
    assert Path(result["summary_json"]).exists()
    assert Path(result["tables_tex"]).exists()

    summary = json.loads(Path(result["summary_json"]).read_text(encoding="utf-8"))
    assert summary["baselines"]["cardd_yolov8n"]["mAP50"] > 0.64
    assert summary["baselines"]["severity_coral"]["qwk"] > 0.73
    assert summary["phase_b"]["severity"]["qwk"] == 0.8227
    assert "yolo26s_seg_p2v2_800" in summary["phase_b"]["detection_single_models"]

    tex = Path(result["tables_tex"]).read_text(encoding="utf-8")
    assert "tab:phaseb_detection" in tex
    assert "tab:phaseb_severity" in tex
    assert "79.59" in tex


def test_compile_benchmark_tables_includes_3seed_severity_and_no_dollar_dash(tmp_path: Path):
    eval_dir = REPO_ROOT / "evaluation"
    reports_dir = tmp_path / "phase_b_reports"
    reports_dir.mkdir()

    det_summary = {
        "single_models": {
            "rtdetr_l_800": {
                "bbox": {"AP": 0.4874, "AP50": 0.6241, "per_class_AP": {"crack": 0.1403}},
                "segm": None,
            }
        },
        "ensemble": {},
    }
    (reports_dir / "cardd_detection_summary.json").write_text(json.dumps(det_summary), encoding="utf-8")

    sev_repro = {
        "conditions": {
            "coral_resnet18_224": {
                "label": "CORAL ResNet-18 (224)",
                "test_aggregate": {
                    "accuracy": {"mean": 0.7010, "sample_sd": 0.0082},
                    "macro_f1": {"mean": 0.6990, "sample_sd": 0.0091},
                    "qwk": {"mean": 0.7280, "sample_sd": 0.0110},
                    "extreme_error_rate": {"mean": 0.0210, "sample_sd": 0.0040},
                },
            },
            "coral_convnext_small_384_tta": {
                "label": "CORAL ConvNeXt-Small (384) + TTA",
                "test_aggregate": {
                    "accuracy": {"mean": 0.7850, "sample_sd": 0.0065},
                    "macro_f1": {"mean": 0.7810, "sample_sd": 0.0070},
                    "qwk": {"mean": 0.8120, "sample_sd": 0.0085},
                    "extreme_error_rate": {"mean": 0.0120, "sample_sd": 0.0020},
                },
            },
        }
    }
    (reports_dir / "severity_repro_summary.json").write_text(json.dumps(sev_repro), encoding="utf-8")

    res = compile_phase_b_benchmark_tables(
        evaluation_dir=eval_dir,
        phase_b_reports_dir=reports_dir,
        out_dir=tmp_path / "compiled",
    )
    tex = Path(res["tables_tex"]).read_text(encoding="utf-8")
    assert "$---$" not in tex
    assert "78.50" in tex and "0.65" in tex
    assert "coral_convnext_small_384_tta" in json.loads(Path(res["summary_json"]).read_text())["phase_b"]["severity_repro"]["conditions"]
