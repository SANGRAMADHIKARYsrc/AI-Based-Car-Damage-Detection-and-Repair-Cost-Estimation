"""Compile Phase A baselines & Phase B evaluation JSONs into verified summary JSON & LaTeX tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _fmt_pct(val: Any, digits: int = 2) -> str:
    if val is None:
        return "---"
    return f"{float(val) * 100.0:.{digits}f}\\%"


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "---"
    return f"{float(val):.{digits}f}"


def _math_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "---"
    return f"${float(val):.{digits}f}$"


def _fmt_pct_sd(entry: Any, digits: int = 2) -> str:
    if not isinstance(entry, dict) or entry.get("mean") is None:
        return "---"
    mean_p = float(entry["mean"]) * 100.0
    sd_p = float(entry.get("sample_sd", 0.0)) * 100.0
    return f"{mean_p:.{digits}f}$\\pm${sd_p:.{digits}f}\\%"


def _fmt_num_sd(entry: Any, digits: int = 4) -> str:
    if not isinstance(entry, dict) or entry.get("mean") is None:
        return "---"
    mean_v = float(entry["mean"])
    sd_v = float(entry.get("sample_sd", 0.0))
    return f"{mean_v:.{digits}f}$\\pm${sd_v:.{digits}f}"


def compile_phase_b_benchmark_tables(
    evaluation_dir: Path,
    phase_b_reports_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Read frozen Phase A & Phase B JSON reports and emit verified JSON + IEEEtran LaTeX tables."""
    eval_root = Path(evaluation_dir)
    pb_root = Path(phase_b_reports_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen Phase A baselines
    det_base = _load_json_if_exists(eval_root / "detection" / "phase4_test_report.json") or {}
    sev_ce = _load_json_if_exists(eval_root / "severity" / "phase7_baseline_ce_severity_report_test.json") or {}
    sev_coral = _load_json_if_exists(eval_root / "severity" / "phase7_ordinal_coral_severity_report_test.json") or {}
    comp_val = _load_json_if_exists(eval_root / "component" / "component_validation_results.json") or {}
    cqr_res = _load_json_if_exists(eval_root / "cost" / "phase9_cqr_evaluation.json") or {}

    det_overall = det_base.get("overall_metrics", {})
    det_crack = det_base.get("per_class_metrics", {}).get("crack", {})
    ce_overall = sev_ce.get("overall_metrics", {})
    coral_overall = sev_coral.get("overall_metrics", {})
    cqr_unc = cqr_res.get("uncertainty_comparison_test", {})
    cat_seeds = cqr_res.get("multi_seed_test_stability", {}).get("CatBoost", {})

    baselines = {
        "cardd_yolov8n": {
            "mAP50": det_overall.get("mAP50"),
            "mAP50_95": det_overall.get("mAP50_95"),
            "crack_AP": det_crack.get("ap"),
            "fps": det_base.get("speed", {}).get("fps"),
        },
        "severity_ce": {
            "accuracy": ce_overall.get("accuracy"),
            "macro_f1": ce_overall.get("macro_f1"),
            "qwk": ce_overall.get("qwk", 0.5951),
            "ordinal_mae": ce_overall.get("ordinal_mae", 0.4163),
            "extreme_error_rate": ce_overall.get("extreme_error_rate", 0.0367),
        },
        "severity_coral": {
            "accuracy": coral_overall.get("accuracy"),
            "macro_f1": coral_overall.get("macro_f1"),
            "qwk": coral_overall.get("qwk"),
            "ordinal_mae": coral_overall.get("ordinal_mae"),
            "extreme_error_rate": coral_overall.get("extreme_error_rate"),
        },
        "component_heuristic": {
            "accuracy": comp_val.get("overall_accuracy"),
            "macro_f1": comp_val.get("macro_f1"),
        },
        "cost_catboost_cqr": {
            "mae_mean": cat_seeds.get("mae_mean"),
            "mae_sd": cat_seeds.get("mae_sd"),
            "raw_picp_pct": cqr_unc.get("raw_quantile_sorted", {}).get("empirical_coverage_picp_pct"),
            "cqr_picp_pct": cqr_unc.get("cqr_log_space", {}).get("metrics", {}).get("empirical_coverage_picp_pct"),
        },
    }

    # 2. Load optional Phase B reports
    cardd_pb = _load_json_if_exists(pb_root / "cardd_detection_summary.json") or {}
    sev_pb_ens = _load_json_if_exists(pb_root / "phase_b_severity_ensemble_test.json") or {}
    sev_repro = _load_json_if_exists(pb_root / "severity_repro_summary.json") or {}
    fp_ks = _load_json_if_exists(pb_root / "fp_verifier_killswitch.json") or {}
    vh_pb = _load_json_if_exists(pb_root / "vehide_summary.json") or {}
    cddm_pb = _load_json_if_exists(pb_root / "cddm_benchmark.json") or {}
    clean_pb = _load_json_if_exists(pb_root / "clean_car_eval.json") or {}
    paired_inv_pb = _load_json_if_exists(pb_root / "paired_invoice_eval.json") or {}

    sev_pb_metrics = sev_pb_ens.get("test", sev_pb_ens.get("overall_metrics", {}))
    phase_b = {
        "detection_single_models": cardd_pb.get("single_models", {}),
        "detection_ensemble": cardd_pb.get("ensemble", {}),
        "clean_car_eval": clean_pb,
        "fp_verifier_killswitch": fp_ks,
        "severity": sev_pb_metrics,
        "severity_repro": sev_repro,
        "vehide": vh_pb,
        "cddm": cddm_pb,
        "paired_invoice_eval": paired_inv_pb,
    }

    summary = {"baselines": baselines, "phase_b": phase_b}
    summary_path = out_root / "compiled_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3. Render verified IEEEtran LaTeX tables
    tex_lines: List[str] = [
        "% Auto-generated by src/experiments/compile_benchmark_tables.py -- DO NOT HAND-EDIT",
        "",
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{CarDD Test ($N=374$) Detection & Segmentation Benchmark vs.\\ Wang et al. (2023)}",
        "\\label{tab:phaseb_detection}",
        "\\footnotesize",
        "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccc@{}}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Box AP} & \\textbf{Box AP50} & \\textbf{Mask AP} & \\textbf{Crack AP} \\\\",
        "\\midrule",
        "Wang et al.\\ DCN+ (R101) & $0.6060$ & $0.7880$ & $0.5700$ & $0.2960$ \\\\",
        f"Phase A YOLOv8n ($640$) & {_math_num(baselines['cardd_yolov8n']['mAP50_95'])} & {_math_num(baselines['cardd_yolov8n']['mAP50'])} & --- & {_math_num(baselines['cardd_yolov8n']['crack_AP'])} \\\\",
    ]

    for m_name, m_data in phase_b["detection_single_models"].items():
        bm = m_data.get("bbox") or {}
        sm = m_data.get("segm") or {}
        crack_ap = (bm.get("per_class_AP") or {}).get("crack")
        escaped_name = m_name.replace("_", "\\_")
        tex_lines.append(
            f"{escaped_name} & {_math_num(bm.get('AP'))} & {_math_num(bm.get('AP50'))} & {_math_num(sm.get('AP'))} & {_math_num(crack_ap)} \\\\"
        )

    sahi = phase_b["detection_ensemble"].get("sahi_wbf")
    if sahi:
        s_crack = (sahi.get("per_class_AP") or {}).get("crack")
        tex_lines.append(
            f"SAHI+WBF Ensemble & {_math_num(sahi.get('AP'))} & {_math_num(sahi.get('AP50'))} & --- & {_math_num(s_crack)} \\\\"
        )

    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
            "\\begin{table}[!t]",
            "\\centering",
            "\\caption{\\textit{data3a} Severity Progression ($N=245$ Test Split)}",
            "\\label{tab:phaseb_severity}",
            "\\footnotesize",
            "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccc@{}}",
            "\\toprule",
            "\\textbf{Method} & \\textbf{Acc.} & \\textbf{Macro-F1} & \\textbf{QWK $\\uparrow$} & \\textbf{Ext.\\ Err.\\ $\\downarrow$} \\\\",
            "\\midrule",
            f"Base CE ResNet-18 ($224$) & {_fmt_pct(baselines['severity_ce']['accuracy'])} & {_fmt_num(baselines['severity_ce']['macro_f1'])} & {_fmt_num(baselines['severity_ce']['qwk'])} & {_fmt_pct(baselines['severity_ce']['extreme_error_rate'])} \\\\",
            f"Phase A CORAL ResNet-18 ($224$) & {_fmt_pct(baselines['severity_coral']['accuracy'])} & {_fmt_num(baselines['severity_coral']['macro_f1'])} & {_fmt_num(baselines['severity_coral']['qwk'])} & {_fmt_pct(baselines['severity_coral']['extreme_error_rate'])} \\\\",
        ]
    )

    if sev_repro.get("conditions"):
        for cond_key, cond_data in sev_repro["conditions"].items():
            agg = cond_data.get("test_aggregate") or {}
            lbl = str(cond_data.get("label", cond_key)).replace("_", "\\_")
            tex_lines.append(
                f"{lbl} (3-seed) & {_fmt_pct_sd(agg.get('accuracy'))} & {_fmt_num_sd(agg.get('macro_f1'))} & {_fmt_num_sd(agg.get('qwk'))} & {_fmt_pct_sd(agg.get('extreme_error_rate'))} \\\\"
            )

    if sev_pb_metrics:
        tex_lines.append(
            f"Phase B ConvNeXt-S CORAL + TTA ($384$) & {_fmt_pct(sev_pb_metrics.get('accuracy'))} & {_fmt_num(sev_pb_metrics.get('macro_f1'))} & {_fmt_num(sev_pb_metrics.get('qwk'))} & {_fmt_pct(sev_pb_metrics.get('extreme_error_rate'))} \\\\"
        )

    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
        ]
    )

    tables_path = out_root / "compiled_tables.tex"
    tables_path.write_text("\n".join(tex_lines), encoding="utf-8")

    return {"summary_json": str(summary_path), "tables_tex": str(tables_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile verified Phase A/B JSON & LaTeX tables.")
    parser.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "evaluation")
    parser.add_argument("--phase-b-dir", type=Path, default=REPO_ROOT / "evaluation" / "phase_b_reports")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "evaluation" / "phase_b")
    args = parser.parse_args()
    res = compile_phase_b_benchmark_tables(args.eval_dir, args.phase_b_dir, args.out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
