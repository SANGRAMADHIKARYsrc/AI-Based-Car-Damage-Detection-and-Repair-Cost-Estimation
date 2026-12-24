"""Step 3 — Route A Paired-Invoice Benchmark (P0-P4), Vehicle Bootstrap, Split CQR & EXIF Scrubber."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost.residual_pricing import ResidualCatalogPricer, compute_base_catalog_inr

INVOICE_TEMPLATE_COLUMNS: List[str] = [
    "event_id",
    "vehicle_id",
    "workshop_code",
    "event_date",
    "make",
    "model",
    "variant",
    "year",
    "region",
    "brand_tier",
    "image_views",
    "component",
    "damage_type",
    "severity_level",
    "damage_area_ratio",
    "num_blended_panels",
    "pre_inspection_action_policy",
    "catalog_version",
    "quote_inr",
    "invoice_inr",
    "parts_inr",
    "paint_inr",
    "labor_inr",
    "taxes_inr",
    "discounts_inr",
    "unrelated_service_inr",
    "hidden_damage_flag",
]


def strip_image_exif(src_path: Path, dst_path: Path) -> Path:
    """Copy image pixel contents to dst_path with all EXIF and identifying metadata stripped."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        clean = Image.fromarray(np.asarray(rgb))
        clean.save(dst, format=im.format or "JPEG", quality=95)
    return dst


def write_invoice_intake_template(out_csv: Path) -> Path:
    """Write a documented empty workshop invoice schema CSV excluding PII columns."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=INVOICE_TEMPLATE_COLUMNS).to_csv(out_path, index=False)
    return out_path


def _winkler_score(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    width = hi - lo
    below = np.maximum(lo - y_true, 0.0) * (2.0 / alpha)
    above = np.maximum(y_true - hi, 0.0) * (2.0 / alpha)
    return float(np.mean(width + below + above))


def fit_split_cqr_intervals(
    cal_true: Sequence[float],
    cal_lo: Sequence[float],
    cal_hi: Sequence[float],
    test_lo: Sequence[float],
    test_hi: Sequence[float],
    alpha: float = 0.10,
    test_true: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compute exact finite-sample Split CQR intervals with n_cal rank overflow guard."""
    y_cal = np.asarray(cal_true, dtype=np.float64)
    lo_cal = np.minimum(np.asarray(cal_lo, dtype=np.float64), np.asarray(cal_hi, dtype=np.float64))
    hi_cal = np.maximum(np.asarray(cal_lo, dtype=np.float64), np.asarray(cal_hi, dtype=np.float64))
    n_cal = int(len(y_cal))
    rank_1based = int(math.ceil((1.0 - alpha) * (n_cal + 1)))

    if n_cal == 0 or rank_1based > n_cal:
        return {
            "finite_interval": False,
            "n_cal": n_cal,
            "alpha": float(alpha),
            "order_rank_1based": rank_1based,
            "reason": f"Calibration rank ceil((1-{alpha})*({n_cal}+1))={rank_1based} exceeds n_cal={n_cal}.",
        }

    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    scores_sorted = np.sort(scores)
    q_hat = float(scores_sorted[rank_1based - 1])

    raw_lo = np.minimum(np.asarray(test_lo, dtype=np.float64), np.asarray(test_hi, dtype=np.float64))
    raw_hi = np.maximum(np.asarray(test_lo, dtype=np.float64), np.asarray(test_hi, dtype=np.float64))
    cqr_lo = np.maximum(raw_lo - q_hat, 0.0)
    cqr_hi = np.maximum(raw_hi + q_hat, cqr_lo)

    out: Dict[str, Any] = {
        "finite_interval": True,
        "n_cal": n_cal,
        "alpha": float(alpha),
        "nominal_coverage": round(1.0 - alpha, 4),
        "order_rank_1based": rank_1based,
        "q_hat_inr": round(q_hat, 2),
        "cqr_lower_inr": np.round(cqr_lo, 2).tolist(),
        "cqr_upper_inr": np.round(cqr_hi, 2).tolist(),
        "cqr_mean_width_inr": round(float(np.mean(cqr_hi - cqr_lo)), 2),
    }
    if test_true is not None:
        yt = np.asarray(test_true, dtype=np.float64)
        raw_cov = np.logical_and(yt >= raw_lo, yt <= raw_hi)
        cqr_cov = np.logical_and(yt >= cqr_lo, yt <= cqr_hi)
        out["raw_coverage_count"] = int(np.sum(raw_cov))
        out["raw_coverage_rate"] = round(float(np.mean(raw_cov)), 4)
        out["raw_mean_width_inr"] = round(float(np.mean(raw_hi - raw_lo)), 2)
        out["raw_winkler_score_inr"] = round(_winkler_score(yt, raw_lo, raw_hi, alpha), 2)
        out["cqr_coverage_count"] = int(np.sum(cqr_cov))
        out["cqr_coverage_rate"] = round(float(np.mean(cqr_cov)), 4)
        out["cqr_winkler_score_inr"] = round(_winkler_score(yt, cqr_lo, cqr_hi, alpha), 2)
    return out


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    denom = float(np.sum(np.abs(y_true)))
    return {
        "mae_inr": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "medae_inr": round(float(median_absolute_error(y_true, y_pred)), 2),
        "rmse_inr": round(float(math.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "wape": round(float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0, 4),
    }


def _vehicle_clustered_bootstrap_diff(
    vehicle_ids: np.ndarray,
    abs_err_p3: np.ndarray,
    abs_err_p4: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    diffs = abs_err_p4 - abs_err_p3  # negative favors P4
    unique_vehs = np.unique(vehicle_ids)
    veh_to_indices = {v: np.where(vehicle_ids == v)[0] for v in unique_vehs}

    rng = np.random.default_rng(seed)
    boot_means: List[float] = []
    n_vehs = len(unique_vehs)
    for _ in range(max(n_bootstrap, 1)):
        sampled_vehs = rng.choice(unique_vehs, size=n_vehs, replace=True)
        idx_list = np.concatenate([veh_to_indices[v] for v in sampled_vehs])
        boot_means.append(float(np.mean(diffs[idx_list])))

    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    return {
        "num_vehicles": int(n_vehs),
        "num_events": int(len(diffs)),
        "mean_abs_error_diff_inr": round(float(np.mean(diffs)), 2),
        "ci95_low_inr": round(ci_lo, 2),
        "ci95_high_inr": round(ci_hi, 2),
        "is_inconclusive": bool(ci_lo <= 0.0 <= ci_hi),
    }


def _make_cb(random_state: int, loss_function: str = "RMSE", iterations: int = 250) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        depth=4,
        learning_rate=0.06,
        loss_function=loss_function,
        random_seed=random_state,
        allow_writing_files=False,
        verbose=False,
    )


def evaluate_paired_invoice_benchmark(
    df: pd.DataFrame,
    target_col: str = "invoice_inr",
    group_col: str = "vehicle_id",
    n_splits: int = 4,
    n_bootstrap: int = 300,
    alpha: float = 0.10,
    random_state: int = 42,
    cb_iterations: int = 250,
) -> Dict[str, Any]:
    """Compare P0..P4 on identical vehicle-grouped CV splits with CQR & paired bootstrap."""
    work = df.copy().reset_index(drop=True)
    for col, default in [
        ("make", "Unknown"),
        ("model", "Unknown"),
        ("year", 2020),
        ("region", "Unknown"),
        ("brand_tier", "standard"),
        ("component", "front_bumper"),
        ("severity_level", 1),
        ("damage_area_ratio", 0.10),
        ("num_blended_panels", 1),
    ]:
        if col not in work.columns:
            work[col] = default

    y = work[target_col].to_numpy(dtype=np.float64)
    if np.any(y <= 0.0) or np.isnan(y).any():
        raise ValueError(f"All '{target_col}' values must be strictly positive.")

    p2_base = np.array([compute_base_catalog_inr(row) for _, row in work.iterrows()], dtype=np.float64)
    meta_cols = ["make", "model", "year", "region", "brand_tier"]
    meta_df = work[meta_cols].copy()
    for c in ("make", "model", "region", "brand_tier"):
        meta_df[c] = meta_df[c].astype(str)
    meta_df["year"] = meta_df["year"].astype(float)

    p3_df = meta_df.copy()
    p3_df["base_catalog_inr"] = p2_base
    p3_df["log_base_catalog_inr"] = np.log1p(p2_base)

    groups = work[group_col].astype(str).to_numpy()
    n_unique_groups = len(np.unique(groups))
    eff_splits = min(n_splits, n_unique_groups)
    if eff_splits < 2:
        raise ValueError("Need at least 2 distinct vehicles for grouped cross-validation.")

    gkf = GroupKFold(n_splits=eff_splits)
    oof_p0 = np.zeros_like(y)
    oof_p1 = np.zeros_like(y)
    oof_p2 = p2_base.copy()
    oof_p3 = np.zeros_like(y)
    oof_p4 = np.zeros_like(y)
    oof_q05_raw = np.zeros_like(y)
    oof_q95_raw = np.zeros_like(y)
    oof_q05_cqr = np.zeros_like(y)
    oof_q95_cqr = np.zeros_like(y)
    leakage_count = 0

    for tr_idx, va_idx in gkf.split(work, y, groups=groups):
        overlap = set(groups[tr_idx]).intersection(set(groups[va_idx]))
        leakage_count += len(overlap)

        # P0: training median
        oof_p0[va_idx] = float(np.median(y[tr_idx]))

        # P1: vehicle metadata only -> log(y+1)
        m1 = _make_cb(random_state, "RMSE", iterations=cb_iterations)
        m1.fit(meta_df.iloc[tr_idx], np.log1p(y[tr_idx]), cat_features=["make", "model", "region", "brand_tier"])
        oof_p1[va_idx] = np.maximum(np.expm1(m1.predict(meta_df.iloc[va_idx])), 0.0)

        # P3: catalog + metadata residual (no visual damage columns)
        tr_res_p3 = np.log1p(y[tr_idx]) - np.log1p(p2_base[tr_idx])
        m3 = _make_cb(random_state, "RMSE", iterations=cb_iterations)
        m3.fit(p3_df.iloc[tr_idx], tr_res_p3, cat_features=["make", "model", "region", "brand_tier"])
        oof_p3[va_idx] = np.maximum(np.expm1(np.log1p(p2_base[va_idx]) + m3.predict(p3_df.iloc[va_idx])), 0.0)

        # P4: P3 + predicted visual features (ResidualCatalogPricer)
        pricer = ResidualCatalogPricer(alpha=alpha, random_state=random_state, iterations=cb_iterations)
        pricer.fit(work.iloc[tr_idx], target_col=target_col, group_col=group_col)
        va_p4 = pricer.predict(work.iloc[va_idx])
        oof_p4[va_idx] = va_p4["predicted_cost_inr"].to_numpy(dtype=np.float64)

        # Quantile models + inner calibration split for CQR bounds on P4 inputs
        X_tr, _ = pricer._build_features(work.iloc[tr_idx])
        X_va, _ = pricer._build_features(work.iloc[va_idx])
        inner_cut = max(int(0.75 * len(tr_idx)), 1)
        tr_sub, cal_sub = tr_idx[:inner_cut], tr_idx[inner_cut:]
        q_lo = _make_cb(random_state, f"Quantile:alpha={alpha / 2.0}", iterations=cb_iterations)
        q_hi = _make_cb(random_state, f"Quantile:alpha={1.0 - alpha / 2.0}", iterations=cb_iterations)
        q_lo.fit(X_tr.iloc[:inner_cut], y[tr_sub], cat_features=list(ResidualCatalogPricer.CATEGORICAL_COLS))
        q_hi.fit(X_tr.iloc[:inner_cut], y[tr_sub], cat_features=list(ResidualCatalogPricer.CATEGORICAL_COLS))

        va_lo = q_lo.predict(X_va)
        va_hi = q_hi.predict(X_va)
        oof_q05_raw[va_idx] = np.minimum(va_lo, va_hi)
        oof_q95_raw[va_idx] = np.maximum(va_lo, va_hi)

        if len(cal_sub) >= max(int(math.ceil(1.0 / alpha)), 1):
            cqr_fold = fit_split_cqr_intervals(
                y[cal_sub],
                q_lo.predict(X_tr.iloc[inner_cut:]),
                q_hi.predict(X_tr.iloc[inner_cut:]),
                va_lo,
                va_hi,
                alpha=alpha,
            )
            if cqr_fold["finite_interval"]:
                oof_q05_cqr[va_idx] = cqr_fold["cqr_lower_inr"]
                oof_q95_cqr[va_idx] = cqr_fold["cqr_upper_inr"]
                continue
        oof_q05_cqr[va_idx] = oof_q05_raw[va_idx]
        oof_q95_cqr[va_idx] = oof_q95_raw[va_idx]

    models_summary = {
        "P0": _regression_metrics(y, oof_p0),
        "P1": _regression_metrics(y, oof_p1),
        "P2": _regression_metrics(y, oof_p2),
        "P3": _regression_metrics(y, oof_p3),
        "P4": _regression_metrics(y, oof_p4),
    }

    abs_err_p3 = np.abs(y - oof_p3)
    abs_err_p4 = np.abs(y - oof_p4)
    diff_boot = _vehicle_clustered_bootstrap_diff(
        groups, abs_err_p3, abs_err_p4, n_bootstrap=n_bootstrap, seed=random_state
    )

    per_component = {
        str(comp): _regression_metrics(y[idx], oof_p4[idx])
        for comp, idx in work.groupby("component").groups.items()
    }

    raw_cov = np.logical_and(y >= oof_q05_raw, y <= oof_q95_raw)
    cqr_cov = np.logical_and(y >= oof_q05_cqr, y <= oof_q95_cqr)
    uncertainty = {
        "nominal_coverage": round(1.0 - alpha, 4),
        "raw_coverage_count": int(np.sum(raw_cov)),
        "raw_coverage_rate": round(float(np.mean(raw_cov)), 4),
        "raw_mean_width_inr": round(float(np.mean(oof_q95_raw - oof_q05_raw)), 2),
        "raw_winkler_inr": round(_winkler_score(y, oof_q05_raw, oof_q95_raw, alpha), 2),
        "cqr_coverage_count": int(np.sum(cqr_cov)),
        "cqr_coverage_rate": round(float(np.mean(cqr_cov)), 4),
        "cqr_mean_width_inr": round(float(np.mean(oof_q95_cqr - oof_q05_cqr)), 2),
        "cqr_winkler_inr": round(_winkler_score(y, oof_q05_cqr, oof_q95_cqr, alpha), 2),
    }

    return {
        "n_events": len(work),
        "n_vehicles": n_unique_groups,
        "group_leakage_count": leakage_count,
        "models": models_summary,
        "paired_bootstrap_p4_minus_p3": diff_boot,
        "p4_minus_p2_mae_inr": round(models_summary["P4"]["mae_inr"] - models_summary["P2"]["mae_inr"], 2),
        "p4_by_component": per_component,
        "uncertainty": uncertainty,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate paired workshop invoices (P0-P4) or emit template.")
    parser.add_argument("--invoices-csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "evaluation/phase_b_reports/paired_invoice_eval.json")
    parser.add_argument("--emit-template", type=Path, default=None)
    args = parser.parse_args()

    if args.emit_template:
        t_path = write_invoice_intake_template(args.emit_template)
        print(f"Wrote paired-invoice intake template -> {t_path}")
        return
    if not args.invoices_csv or not args.invoices_csv.exists():
        raise FileNotFoundError("Provide an existing --invoices-csv or use --emit-template.")

    df = pd.read_csv(args.invoices_csv)
    report = evaluate_paired_invoice_benchmark(df)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
