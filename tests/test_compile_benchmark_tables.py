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
