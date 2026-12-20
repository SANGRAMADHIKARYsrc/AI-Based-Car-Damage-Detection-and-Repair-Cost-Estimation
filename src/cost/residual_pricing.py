"""Physics-informed ResidualCatalogPricer (CatBoost log-residual + Split CQR + GroupKFold)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from src.cost.part_catalog_estimator import (
    GST_RATE,
    PANEL_PAINT_FACTOR,
    PAINTABLE_COMPONENTS,
    STATIC_FALLBACK_PART_PRICES_INR,
    TIER_LABOUR_RATES_INR,
    TIER_PAINT_BASE_INR,
    TIER_STATIC_MULTIPLIER,
)


def compute_base_catalog_inr(row: pd.Series | Dict[str, Any]) -> float:
    """Compute deterministic OEM + labour + multi-panel paint-blend floor price in INR."""
    comp = str(row.get("component", "front_bumper")).strip().lower()
    tier = str(row.get("brand_tier", "standard")).strip().lower()
    sev = int(row.get("severity_level", 1))
    area = float(row.get("damage_area_ratio", 0.1))
    n_panels = max(int(row.get("num_blended_panels", 1)), 1)

    part_base = STATIC_FALLBACK_PART_PRICES_INR.get(comp, 4000.0)
    tier_mult = TIER_STATIC_MULTIPLIER.get(tier, 1.0)
    sev_factor = 0.25 if sev == 0 else (0.55 if sev == 1 else 1.0)
    part_cost = part_base * tier_mult * (sev_factor + 0.5 * area)

    labour_hrs = 1.5 + 1.5 * sev + 0.75 * (n_panels - 1)
    labour_rate = TIER_LABOUR_RATES_INR.get(tier, 600.0)
    labour_cost = labour_hrs * labour_rate

    paint_cost = 0.0
    if comp in PAINTABLE_COMPONENTS:
        paint_base = TIER_PAINT_BASE_INR.get(tier, 4000.0)
        panel_factor = PANEL_PAINT_FACTOR.get(comp, 1.0)
        blend_mult = 1.0 + 0.35 * max(n_panels - 1, 0)
        paint_cost = paint_base * panel_factor * blend_mult * (0.6 + 0.2 * sev)

    subtotal = max(part_cost + labour_cost + paint_cost, 500.0)
    return float(subtotal * (1.0 + GST_RATE))


class ResidualCatalogPricer:
    """Learns log-residual adjustments over catalog physics pricing with Split CQR intervals."""

    CATEGORICAL_COLS = ("component", "brand_tier")

    def __init__(
        self,
        alpha: float = 0.10,
        random_state: int = 42,
        iterations: int = 250,
        depth: int = 4,
        learning_rate: float = 0.06,
    ) -> None:
        if not 0.0 < alpha < 0.5:
            raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.iterations = int(iterations)
        self.depth = int(depth)
        self.learning_rate = float(learning_rate)

        self.model_: Optional[CatBoostRegressor] = None
        self.q_hat_log_: float = 0.15
        self.feature_cols_: List[str] = []

    def _build_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        work = df.copy()
        base_est = np.array([compute_base_catalog_inr(row) for _, row in work.iterrows()], dtype=np.float64)
        work["base_catalog_inr"] = base_est
        work["log_base_catalog_inr"] = np.log1p(base_est)
        if "damage_area_ratio" not in work.columns:
            work["damage_area_ratio"] = 0.10
        if "num_blended_panels" not in work.columns:
            work["num_blended_panels"] = 1
        if "severity_level" not in work.columns:
            work["severity_level"] = 1
        if "component" not in work.columns:
            work["component"] = "front_bumper"
        if "brand_tier" not in work.columns:
            work["brand_tier"] = "standard"

        feat_cols = [
            "component",
            "brand_tier",
            "severity_level",
            "damage_area_ratio",
            "num_blended_panels",
            "base_catalog_inr",
            "log_base_catalog_inr",
        ]
        for col in ("component", "brand_tier"):
            work[col] = work[col].astype(str)
        return work[feat_cols], base_est

    def _make_regressor(self) -> CatBoostRegressor:
        return CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function="RMSE",
            random_seed=self.random_state,
            allow_writing_files=False,
            verbose=False,
        )

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "invoice_inr",
        group_col: Optional[str] = None,
    ) -> "ResidualCatalogPricer":
        """Fit CatBoost log-residual model and calibrate symmetric Split Conformal half-width."""
        if target_col not in df.columns:
            raise ValueError(f"Missing target column '{target_col}'")
        y = df[target_col].to_numpy(dtype=np.float64)
        if np.any(y <= 0.0) or np.isnan(y).any():
            raise ValueError(f"All '{target_col}' values must be strictly positive numbers")

        X, base_est = self._build_features(df)
        self.feature_cols_ = list(X.columns)
        log_residual = np.log1p(y) - np.log1p(base_est)

        # Group-aware split for unbiased CQR residual calibration when possible
        n = len(df)
        if group_col and group_col in df.columns and df[group_col].nunique() >= 4:
            gkf = GroupKFold(n_splits=4)
            tr_idx, cal_idx = next(gkf.split(X, log_residual, groups=df[group_col]))
        else:
            perm = np.random.default_rng(self.random_state).permutation(n)
            cut = max(int(0.75 * n), 1)
            tr_idx, cal_idx = perm[:cut], perm[cut:] if cut < n else perm

        cal_model = self._make_regressor()
        cal_model.fit(
            X.iloc[tr_idx],
            log_residual[tr_idx],
            cat_features=list(self.CATEGORICAL_COLS),
        )
        cal_preds = cal_model.predict(X.iloc[cal_idx])
        abs_errs = np.abs(log_residual[cal_idx] - cal_preds)
        n_cal = len(abs_errs)
        q_level = min(max(((1.0 - self.alpha) * (n_cal + 1)) / max(n_cal, 1), 0.0), 1.0)
        self.q_hat_log_ = float(np.quantile(abs_errs, q_level, method="higher" if hasattr(np, "quantile") else "linear"))

        # Refit final point regressor on all provided training rows
        final_model = self._make_regressor()
        final_model.fit(X, log_residual, cat_features=list(self.CATEGORICAL_COLS))
        self.model_ = final_model
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict point INR cost + Split Conformal [lower_inr, upper_inr] intervals."""
        if self.model_ is None:
            raise RuntimeError("ResidualCatalogPricer must be fitted before calling predict().")
        X, base_est = self._build_features(df)
        pred_res = self.model_.predict(X)
        pred_log = np.log1p(base_est) + pred_res
        point_inr = np.maximum(np.expm1(pred_log), 0.0)
        lower_inr = np.maximum(np.expm1(pred_log - self.q_hat_log_), 0.0)
        upper_inr = np.maximum(np.expm1(pred_log + self.q_hat_log_), point_inr)
        return pd.DataFrame(
            {
                "base_catalog_inr": np.round(base_est, 2),
                "predicted_cost_inr": np.round(point_inr, 2),
                "lower_inr": np.round(lower_inr, 2),
                "upper_inr": np.round(upper_inr, 2),
                "target_coverage": round(1.0 - self.alpha, 3),
            },
            index=df.index,
        )

    def evaluate_grouped_cv(
        self,
        df: pd.DataFrame,
        target_col: str = "invoice_inr",
        group_col: str = "vehicle_id",
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Run strict GroupKFold CV and verify zero group leakage across folds."""
        if group_col not in df.columns:
            raise ValueError(f"Missing grouping column '{group_col}'")
        gkf = GroupKFold(n_splits=n_splits)
        groups = df[group_col].astype(str)

        oof_true: List[float] = []
        oof_pred: List[float] = []
        oof_lo: List[float] = []
        oof_hi: List[float] = []
        leakage_count = 0

        for tr_idx, va_idx in gkf.split(df, df[target_col], groups=groups):
            overlap = set(groups.iloc[tr_idx]).intersection(set(groups.iloc[va_idx]))
            leakage_count += len(overlap)

            fold_pricer = ResidualCatalogPricer(
                alpha=self.alpha,
                random_state=self.random_state,
                iterations=self.iterations,
                depth=self.depth,
                learning_rate=self.learning_rate,
            )
            fold_pricer.fit(df.iloc[tr_idx], target_col=target_col, group_col=group_col)
            va_preds = fold_pricer.predict(df.iloc[va_idx])

            oof_true.extend(df.iloc[va_idx][target_col].to_numpy(dtype=np.float64).tolist())
            oof_pred.extend(va_preds["predicted_cost_inr"].tolist())
            oof_lo.extend(va_preds["lower_inr"].tolist())
            oof_hi.extend(va_preds["upper_inr"].tolist())

        yt = np.asarray(oof_true, dtype=np.float64)
        yp = np.asarray(oof_pred, dtype=np.float64)
        lo = np.asarray(oof_lo, dtype=np.float64)
        hi = np.asarray(oof_hi, dtype=np.float64)

        covered = np.logical_and(yt >= lo, yt <= hi)
        return {
            "n_splits": n_splits,
            "n_samples": len(df),
            "group_leakage_count": leakage_count,
            "mae_inr": round(float(mean_absolute_error(yt, yp)), 2),
            "r2": round(float(r2_score(yt, yp)), 4),
            "empirical_coverage": round(float(np.mean(covered)), 4),
            "mean_interval_width_inr": round(float(np.mean(hi - lo)), 2),
        }
