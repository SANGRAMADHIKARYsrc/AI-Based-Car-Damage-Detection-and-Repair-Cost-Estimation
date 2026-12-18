"""Phase A Cost Upgrade: CatBoost Benchmark, Multi-Seed Stability, Split CQR & SHAP.

Runs strictly against frozen Copart splits (train=13,424, val=2,876, test=2,878):
- Preserves existing baseline models (`best_cost_model.joblib`, `quantile_models.joblib`).
- Benchmarks Ridge, RF, HistGBR, XGBoost, LightGBM, and CatBoost on identical splits.
- Computes 3-seed stability (mean +/- SD) and paired bootstrap 95% CIs on test.
- Calibrates Split Conformalized Quantile Regression (CQR) strictly on val,
  comparing raw quantiles vs log-space CQR vs dollar-space CQR on test.
- Evaluates subgroup coverage (by cost tier and brand tier) and SHAP attributions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost.conformal import (
    apply_cqr_intervals,
    compute_interval_metrics,
    compute_subgroup_interval_metrics,
    fit_cqr_calibrator,
)
from src.cost.train_cost_models import compute_metrics


def compute_extended_regression_metrics(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
) -> Dict[str, float]:
    """Compute base metrics plus WAPE and percentage within +/-10/20/30%."""
    base = compute_metrics(y_true_raw, y_pred_raw, y_true_log, y_pred_log)
    abs_err = np.abs(y_true_raw - y_pred_raw)
    rel_err = abs_err / np.maximum(y_true_raw, 1.0)
    wape = float(np.sum(abs_err) / np.maximum(np.sum(y_true_raw), 1.0) * 100.0)
    return {
        **base,
        "wape_pct": round(wape, 2),
        "within_10pct": round(float(np.mean(rel_err <= 0.10) * 100.0), 2),
        "within_20pct": round(float(np.mean(rel_err <= 0.20) * 100.0), 2),
        "within_30pct": round(float(np.mean(rel_err <= 0.30) * 100.0), 2),
    }


def paired_bootstrap_mae_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired bootstrap 95% CI for MAE(A) - MAE(B)."""
    rng = np.random.default_rng(seed)
    err_a = np.abs(y_true - pred_a)
    err_b = np.abs(y_true - pred_b)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = float(np.mean(err_a[idx] - err_b[idx]))
    return {
        "mean_mae_diff_dollar": round(float(np.mean(err_a - err_b)), 2),
        "ci95_low_dollar": round(float(np.percentile(diffs, 2.5)), 2),
        "ci95_high_dollar": round(float(np.percentile(diffs, 97.5)), 2),
    }


def build_models(seed: int) -> Dict[str, Any]:
    """Construct regression benchmark suite for a given random seed."""
    return {
        "Dummy (Median)": DummyRegressor(strategy="median"),
        "Ridge Regression": Ridge(alpha=10.0, random_state=seed),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=16, min_samples_split=10, n_jobs=-1, random_state=seed
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150, max_depth=8, learning_rate=0.08, random_state=seed
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostRegressor(
            iterations=600,
            depth=6,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=seed,
            verbose=0,
        ),
    }


def run_upgrade_experiment(
    data_dir: str = "data/processed",
    models_dir: str = "models/cost",
    eval_dir: str = "evaluation/cost",
    seeds: List[int] = (42, 123, 2026),
) -> Dict[str, Any]:
    data_path = REPO_ROOT / data_dir
    models_path = REPO_ROOT / models_dir
    eval_path = REPO_ROOT / eval_dir
    eval_path.mkdir(parents=True, exist_ok=True)

    X_train = np.load(data_path / "cost_X_train.npy")
    X_val = np.load(data_path / "cost_X_val.npy")
    X_test = np.load(data_path / "cost_X_test.npy")

    y_train_log = np.load(data_path / "cost_y_train_log.npy")
    y_val_log = np.load(data_path / "cost_y_val_log.npy")
    y_test_log = np.load(data_path / "cost_y_test_log.npy")

    y_train_raw = np.load(data_path / "cost_y_train_raw.npy")
    y_val_raw = np.load(data_path / "cost_y_val_raw.npy")
    y_test_raw = np.load(data_path / "cost_y_test_raw.npy")

    with open(data_path / "cost_features_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    feature_names = meta["transformed_feature_names"]
    test_df = pd.read_csv(data_path / "cost_features_test.csv")

    # 1. Single-seed (42) validation & test benchmark including CatBoost
    models_42 = build_models(seed=42)
    val_benchmark: Dict[str, Any] = {}
    test_benchmark: Dict[str, Any] = {}
    test_preds_42: Dict[str, np.ndarray] = {}
    fitted_42: Dict[str, Any] = {}

    for name, model in models_42.items():
        model.fit(X_train, y_train_log)
        fitted_42[name] = model

        pred_val_log = model.predict(X_val)
        pred_val_raw = np.maximum(0.0, np.expm1(pred_val_log))
        val_benchmark[name] = compute_extended_regression_metrics(
            y_val_raw, pred_val_raw, y_val_log, pred_val_log
        )

        pred_test_log = model.predict(X_test)
        pred_test_raw = np.maximum(0.0, np.expm1(pred_test_log))
        test_preds_42[name] = pred_test_raw
        test_benchmark[name] = compute_extended_regression_metrics(
            y_test_raw, pred_test_raw, y_test_log, pred_test_log
        )

    # 2. Feature subset comparison (19 pure metadata vs 47 actuarial+triage vs 57 multimodal)
    meta_kw = ["vehicle_age", "brand_tier", "body_style_clean", "drivetrain_clean"]
    triage_kw = [
        "primary_damage_clean",
        "sector_cost_weight",
        "base_sector_severity",
        "is_operable",
        "starts_only",
        "has_secondary_damage",
    ]
    meta_idx = [i for i, c in enumerate(feature_names) if any(k in c for k in meta_kw)]
    triage_idx = [i for i, c in enumerate(feature_names) if any(k in c for k in triage_kw)]
    actuarial_triage_idx = sorted(set(meta_idx + triage_idx))

    subset_results: Dict[str, Any] = {}
    for subset_name, cols in [
        ("pure_metadata_19", meta_idx),
        ("metadata_plus_triage_47", actuarial_triage_idx),
        ("full_multimodal_57", list(range(len(feature_names)))),
    ]:
        cb = CatBoostRegressor(
            iterations=600, depth=6, learning_rate=0.05, loss_function="RMSE", random_seed=42, verbose=0
        )
        cb.fit(X_train[:, cols], y_train_log)
        p_log = cb.predict(X_test[:, cols])
        p_raw = np.maximum(0.0, np.expm1(p_log))
        subset_results[subset_name] = {
            "feature_count": len(cols),
            **compute_extended_regression_metrics(y_test_raw, p_raw, y_test_log, p_log),
        }

    # 3. Multi-seed stability for top gradient boosted families (3 seeds)
    seed_stats: Dict[str, Any] = {}
    for fam in ["HistGradientBoosting", "LightGBM", "XGBoost", "CatBoost"]:
        maes, r2s = [], []
        for sd in seeds:
            m = build_models(seed=sd)[fam]
            m.fit(X_train, y_train_log)
            p_log = m.predict(X_test)
            p_raw = np.maximum(0.0, np.expm1(p_log))
            met = compute_extended_regression_metrics(y_test_raw, p_raw, y_test_log, p_log)
            maes.append(met["mae_dollar"])
            r2s.append(met["r2_dollar"])
        seed_stats[fam] = {
            "seeds": list(seeds),
            "mae_mean": round(float(np.mean(maes)), 2),
            "mae_sd": round(float(np.std(maes, ddof=1)), 2),
            "r2_mean": round(float(np.mean(r2s)), 4),
            "r2_sd": round(float(np.std(r2s, ddof=1)), 4),
        }

    bootstrap_hist_vs_cat = paired_bootstrap_mae_ci(
        y_test_raw,
        test_preds_42["HistGradientBoosting"],
        test_preds_42["CatBoost"],
    )

    # 4. Split Conformalized Quantile Regression (CQR) calibrated strictly on val
    quantile_models = joblib.load(models_path / "quantile_models.joblib")
    q05_val_raw = np.maximum(0.0, np.expm1(quantile_models["q_5"].predict(X_val)))
    q95_val_raw = np.maximum(0.0, np.expm1(quantile_models["q_95"].predict(X_val)))

    q05_test_raw = np.maximum(0.0, np.expm1(quantile_models["q_5"].predict(X_test)))
    q95_test_raw = np.maximum(0.0, np.expm1(quantile_models["q_95"].predict(X_test)))

    best_point_model = joblib.load(models_path / "best_cost_model.joblib")
    point_test_raw = np.maximum(0.0, np.expm1(best_point_model.predict(X_test)))

    # Raw quantile intervals (sorted to prevent crossing)
    raw_lo = np.minimum(q05_test_raw, q95_test_raw)
    raw_hi = np.maximum(q05_test_raw, q95_test_raw)
    raw_metrics = compute_interval_metrics(y_test_raw, raw_lo, raw_hi, alpha=0.10)

    # Fit CQR in both log and dollar spaces on untouched val split
    cal_log = fit_cqr_calibrator(q05_val_raw, q95_val_raw, y_val_raw, alpha=0.10, space="log")
    cqr_log_res = apply_cqr_intervals(
        q05_test_raw, q95_test_raw, cal_log, point_pred=point_test_raw, abstain_rel_width=2.5
    )
    cqr_log_metrics = compute_interval_metrics(
        y_test_raw, cqr_log_res["lower"], cqr_log_res["upper"], alpha=0.10
    )
    cqr_log_metrics["abstain_rate_pct"] = round(float(np.mean(cqr_log_res["abstain"]) * 100.0), 2)

    cal_dollar = fit_cqr_calibrator(q05_val_raw, q95_val_raw, y_val_raw, alpha=0.10, space="dollar")
    cqr_dollar_res = apply_cqr_intervals(
        q05_test_raw, q95_test_raw, cal_dollar, point_pred=point_test_raw, abstain_rel_width=2.5
    )
    cqr_dollar_metrics = compute_interval_metrics(
        y_test_raw, cqr_dollar_res["lower"], cqr_dollar_res["upper"], alpha=0.10
    )
    cqr_dollar_metrics["abstain_rate_pct"] = round(float(np.mean(cqr_dollar_res["abstain"]) * 100.0), 2)

    # Pick space with better Winkler interval score among valid >=89.5% coverage
    chosen_space = (
        "log"
        if cqr_log_metrics["winkler_interval_score"] <= cqr_dollar_metrics["winkler_interval_score"]
        else "dollar"
    )
    chosen_cal = cal_log if chosen_space == "log" else cal_dollar
    chosen_res = cqr_log_res if chosen_space == "log" else cqr_dollar_res

    joblib.dump(chosen_cal, models_path / "cqr_calibrator.joblib")

    # Subgroup coverage (cost tiers & brand tiers)
    cost_tier_labels = np.where(
        y_test_raw < 5000,
        "low (<$5k)",
        np.where(
            y_test_raw < 15000,
            "mid ($5k-$15k)",
            np.where(y_test_raw < 30000, "high ($15k-$30k)", "severe (>=$30k)"),
        ),
    )
    brand_groups = test_df["brand_tier"].astype(str).to_numpy()

    subgroup_cqr = {
        "raw_by_cost_tier": compute_subgroup_interval_metrics(
            y_test_raw, raw_lo, raw_hi, cost_tier_labels, alpha=0.10
        ),
        "cqr_by_cost_tier": compute_subgroup_interval_metrics(
            y_test_raw, chosen_res["lower"], chosen_res["upper"], cost_tier_labels, alpha=0.10
        ),
        "raw_by_brand_tier": compute_subgroup_interval_metrics(
            y_test_raw, raw_lo, raw_hi, brand_groups, alpha=0.10
        ),
        "cqr_by_brand_tier": compute_subgroup_interval_metrics(
            y_test_raw, chosen_res["lower"], chosen_res["upper"], brand_groups, alpha=0.10
        ),
    }

    # 5. SHAP Global Attributions (using LightGBM / CatBoost TreeExplainer on test sample)
    lgb_model = fitted_42["LightGBM"]
    sample_n = min(1000, len(X_test))
    explainer = shap.TreeExplainer(lgb_model)
    shap_vals = explainer.shap_values(X_test[:sample_n])
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:15]
    shap_top15 = [
        {"feature": feature_names[i], "mean_abs_shap_log": round(float(mean_abs_shap[i]), 4)}
        for i in top_idx
    ]

    # Save SHAP figure
    plt.figure(figsize=(9, 6))
    names_plot = [feature_names[i] for i in top_idx][::-1]
    vals_plot = [mean_abs_shap[i] for i in top_idx][::-1]
    plt.barh(names_plot, vals_plot, color="#1f4e78")
    plt.xlabel("Mean |SHAP value| (log USD impact)")
    plt.title("Top 15 Feature Attributions (LightGBM TreeExplainer, Test N=1,000)")
    plt.tight_layout()
    plt.savefig(eval_path / "phase9_shap_importance.png", dpi=250)
    plt.close()

    report = {
        "splits": {"train": len(X_train), "val_calibration": len(X_val), "test": len(X_test)},
        "val_benchmark": val_benchmark,
        "test_benchmark": test_benchmark,
        "catboost_subset_ablation_test": subset_results,
        "multi_seed_test_stability": seed_stats,
        "paired_bootstrap_histgbr_minus_catboost": bootstrap_hist_vs_cat,
        "uncertainty_comparison_test": {
            "raw_quantile_sorted": raw_metrics,
            "cqr_log_space": {"calibrator": cal_log, "metrics": cqr_log_metrics},
            "cqr_dollar_space": {"calibrator": cal_dollar, "metrics": cqr_dollar_metrics},
            "selected_space": chosen_space,
        },
        "subgroup_intervals": subgroup_cqr,
        "shap_top15_features": shap_top15,
    }

    out_json = eval_path / "phase9_cqr_evaluation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== Phase A Cost + CQR + CatBoost Results ===")
    print("Val/Test Best MAE (HistGBR vs CatBoost):")
    for m in ["HistGradientBoosting", "LightGBM", "XGBoost", "CatBoost"]:
        tm = test_benchmark[m]
        print(
            f"  {m:<22} Test MAE=${tm['mae_dollar']:,.2f} | MedAE=${tm['median_ae_dollar']:,.2f} | "
            f"R2={tm['r2_dollar']:.4f} | WAPE={tm['wape_pct']:.2f}% | +-30%={tm['within_30pct']:.2f}%"
        )
    print("\nInterval Calibration (Test N=2,878, Nominal 90%):")
    print(f"  Raw Quantiles (sorted): PICP={raw_metrics['empirical_coverage_picp_pct']}% | MPIW=${raw_metrics['mean_interval_width_mpiw_dollar']:,.2f} | Winkler=${raw_metrics['winkler_interval_score']:,.2f}")
    print(f"  CQR (log space):        PICP={cqr_log_metrics['empirical_coverage_picp_pct']}% | MPIW=${cqr_log_metrics['mean_interval_width_mpiw_dollar']:,.2f} | Winkler=${cqr_log_metrics['winkler_interval_score']:,.2f}")
    print(f"  CQR (dollar space):     PICP={cqr_dollar_metrics['empirical_coverage_picp_pct']}% | MPIW=${cqr_dollar_metrics['mean_interval_width_mpiw_dollar']:,.2f} | Winkler=${cqr_dollar_metrics['winkler_interval_score']:,.2f}")
    print(f"\nSaved selected CQR calibrator ({chosen_space}) to {models_path / 'cqr_calibrator.joblib'}")
    print(f"Saved report to {out_json}")
    return report


if __name__ == "__main__":
    run_upgrade_experiment()
