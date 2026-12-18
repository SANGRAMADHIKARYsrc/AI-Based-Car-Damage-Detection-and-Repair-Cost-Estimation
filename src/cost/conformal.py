"""Split Conformalized Quantile Regression (CQR) for Repair Cost Intervals.

Provides finite-sample distribution-free marginal coverage guarantees on top of
quantile regression bounds (Romano et al., NeurIPS 2019), supporting both
dollar-space additive conformity scores and log-space multiplicative scores.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def _sort_quantiles(q_low: np.ndarray, q_high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resolve quantile crossing by enforcing lo <= hi element-wise."""
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    return np.minimum(lo, hi), np.maximum(lo, hi)


def fit_cqr_calibrator(
    q_low: np.ndarray,
    q_high: np.ndarray,
    y_cal: np.ndarray,
    alpha: float = 0.10,
    space: str = "log",
) -> Dict[str, Any]:
    """Fit a Split CQR calibrator on an untouched calibration split.

    Args:
        q_low: Predicted lower quantiles in dollar space.
        q_high: Predicted upper quantiles in dollar space.
        y_cal: Ground-truth repair costs in dollar space.
        alpha: Miscoverage rate (e.g., 0.10 for 90% nominal coverage).
        space: ``"log"`` (multiplicative symmetry) or ``"dollar"`` (additive).

    Returns:
        Dictionary containing conformal offset ``q_hat`` and calibration metadata.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if space not in ("log", "dollar"):
        raise ValueError(f"Unsupported space '{space}'. Expected 'log' or 'dollar'.")

    lo, hi = _sort_quantiles(q_low, q_high)
    y = np.asarray(y_cal, dtype=float)
    n_cal = len(y)
    if n_cal == 0:
        raise ValueError("Calibration split must not be empty.")

    if space == "log":
        lo_t = np.log1p(np.maximum(lo, 0.0))
        hi_t = np.log1p(np.maximum(hi, 0.0))
        y_t = np.log1p(np.maximum(y, 0.0))
    else:
        lo_t, hi_t, y_t = lo, hi, y

    scores = np.maximum(lo_t - y_t, y_t - hi_t)
    sorted_scores = np.sort(scores)
    rank_idx = min(n_cal - 1, max(0, int(np.ceil((n_cal + 1) * (1.0 - alpha))) - 1))
    q_hat = float(sorted_scores[rank_idx])

    raw_inside = (y >= np.maximum(lo, 0.0)) & (y <= hi)
    return {
        "alpha": float(alpha),
        "nominal_confidence_pct": round((1.0 - alpha) * 100.0, 2),
        "space": space,
        "n_cal": int(n_cal),
        "q_hat": q_hat,
        "raw_cal_coverage_pct": round(float(np.mean(raw_inside) * 100.0), 2),
    }


def apply_cqr_intervals(
    q_low: np.ndarray,
    q_high: np.ndarray,
    calibrator: Dict[str, Any],
    point_pred: Optional[np.ndarray] = None,
    abstain_rel_width: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Apply fitted CQR offset to raw predicted quantile bounds."""
    lo, hi = _sort_quantiles(q_low, q_high)
    q_hat = float(calibrator["q_hat"])
    space = calibrator.get("space", "log")

    if space == "log":
        lo_log = np.maximum(0.0, np.log1p(np.maximum(lo, 0.0)) - q_hat)
        hi_log = np.maximum(lo_log, np.log1p(np.maximum(hi, 0.0)) + q_hat)
        lower = np.expm1(lo_log)
        upper = np.expm1(hi_log)
    else:
        lower = np.maximum(0.0, lo - q_hat)
        upper = np.maximum(lower, hi + q_hat)

    width = upper - lower
    denom = (
        np.maximum(np.asarray(point_pred, dtype=float), 1.0)
        if point_pred is not None
        else np.maximum(0.5 * (lower + upper), 1.0)
    )
    rel_width = width / denom
    abstain = (rel_width > abstain_rel_width).astype(bool)

    return {
        "lower": lower,
        "upper": upper,
        "width": width,
        "rel_width": rel_width,
        "abstain": abstain,
    }


def compute_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Compute PICP, MPIW, median width, and Winkler interval score."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    winkler = (
        width
        + (2.0 / alpha) * np.maximum(lo - y, 0.0)
        + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    )

    return {
        "nominal_confidence_pct": round((1.0 - alpha) * 100.0, 2),
        "empirical_coverage_picp_pct": round(float(np.mean(inside) * 100.0), 2),
        "mean_interval_width_mpiw_dollar": round(float(np.mean(width)), 2),
        "median_interval_width_dollar": round(float(np.median(width)), 2),
        "winkler_interval_score": round(float(np.mean(winkler)), 2),
    }


def compute_subgroup_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate interval coverage and width stratified by subgroup."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    grp = np.asarray(groups)

    out: Dict[str, Dict[str, Any]] = {}
    for g in sorted(set(grp.tolist()), key=lambda x: str(x)):
        mask = grp == g
        if np.sum(mask) == 0:
            continue
        metrics = compute_interval_metrics(y[mask], lo[mask], hi[mask], alpha=alpha)
        out[str(g)] = {"support": int(np.sum(mask)), **metrics}
    return out
