"""TDD tests for Split Conformalized Quantile Regression (CQR)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost.conformal import (
    apply_cqr_intervals,
    compute_interval_metrics,
    compute_subgroup_interval_metrics,
    fit_cqr_calibrator,
)


def test_cqr_finite_sample_coverage_dollar_and_log():
    rng = np.random.default_rng(42)
    n_cal, n_test = 500, 500

    # Synthetic heteroscedastic data where raw quantiles systematically under-cover (~65%)
    y_cal = rng.lognormal(mean=9.0, sigma=0.6, size=n_cal)
    q_low_cal = y_cal * 0.85
    q_high_cal = y_cal * 1.15
    # Add noise so ~35% fall outside raw [q_low, q_high]
    y_cal_obs = y_cal * np.exp(rng.normal(0.0, 0.28, size=n_cal))

    y_test_base = rng.lognormal(mean=9.0, sigma=0.6, size=n_test)
    q_low_test = y_test_base * 0.85
    q_high_test = y_test_base * 1.15
    y_test_obs = y_test_base * np.exp(rng.normal(0.0, 0.28, size=n_test))

    for space in ("log", "dollar"):
        cal = fit_cqr_calibrator(q_low_cal, q_high_cal, y_cal_obs, alpha=0.10, space=space)
        res = apply_cqr_intervals(q_low_test, q_high_test, cal, point_pred=y_test_base)

        assert np.all(res["lower"] >= 0.0)
        assert np.all(res["lower"] <= res["upper"])

        metrics = compute_interval_metrics(y_test_obs, res["lower"], res["upper"], alpha=0.10)
        assert metrics["empirical_coverage_picp_pct"] >= 86.0
        assert metrics["winkler_interval_score"] > 0.0


def test_cqr_handles_quantile_crossing():
    q_low = np.array([12000.0, 5000.0, 8000.0])
    q_high = np.array([9000.0, 7000.0, 8000.0])  # first element crossed
    y_cal = np.array([10500.0, 6500.0, 9500.0])

    cal = fit_cqr_calibrator(q_low, q_high, y_cal, alpha=0.10, space="dollar")
    res = apply_cqr_intervals(q_low, q_high, cal)

    assert np.all(res["lower"] >= 0.0)
    assert np.all(res["lower"] <= res["upper"])


def test_cqr_abstention_flag_on_wide_intervals():
    q_low = np.array([4000.0, 1000.0])
    q_high = np.array([6000.0, 20000.0])
    y_cal = np.array([4500.0, 12000.0, 5500.0, 10000.0])

    cal = fit_cqr_calibrator(
        np.array([4000.0, 4000.0, 4000.0, 4000.0]),
        np.array([6000.0, 6000.0, 6000.0, 6000.0]),
        y_cal,
        alpha=0.10,
        space="dollar",
    )
    point = np.array([5000.0, 5000.0])
    res = apply_cqr_intervals(q_low, q_high, cal, point_pred=point, abstain_rel_width=2.0)

    assert "abstain" in res
    assert res["abstain"].dtype == bool
    assert bool(res["abstain"][1]) is True


def test_subgroup_interval_metrics_breakdown():
    y_true = np.array([2000.0, 3000.0, 15000.0, 25000.0])
    lower = np.array([1500.0, 2500.0, 16000.0, 18000.0])
    upper = np.array([2500.0, 3500.0, 22000.0, 26000.0])
    groups = np.array(["standard", "standard", "luxury", "luxury"])

    sub = compute_subgroup_interval_metrics(y_true, lower, upper, groups, alpha=0.10)
    assert "standard" in sub and "luxury" in sub
    assert sub["standard"]["support"] == 2
    assert sub["standard"]["empirical_coverage_picp_pct"] == 100.0
    assert sub["luxury"]["empirical_coverage_picp_pct"] == 50.0
