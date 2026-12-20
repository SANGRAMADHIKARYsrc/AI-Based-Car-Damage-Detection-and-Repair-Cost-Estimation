"""TDD tests for ResidualCatalogPricer (CatBoost residual over catalog + Split CQR + GroupKFold)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost.residual_pricing import ResidualCatalogPricer


def _make_synthetic_invoice_df(n_rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    components = ["front_bumper", "door", "hood", "fender", "windshield_glass"]
    tiers = ["economy", "standard", "premium", "luxury"]
    rows = []
    for i in range(n_rows):
        comp = components[i % len(components)]
        tier = tiers[i % len(tiers)]
        sev = int(i % 3)
        area = float(rng.uniform(0.03, 0.35))
        n_panels = 1 + int(i % 3 == 0)
        base_est = {"front_bumper": 4500.0, "door": 8500.0, "hood": 6800.0, "fender": 3800.0, "windshield_glass": 5500.0}[comp]
        tier_mult = {"economy": 0.9, "standard": 1.0, "premium": 1.4, "luxury": 2.6}[tier]
        true_inr = base_est * tier_mult * (1.0 + 0.45 * sev + 0.6 * area + 0.25 * (n_panels - 1))
        noise = float(rng.normal(1.0, 0.04))
        rows.append(
            {
                "vehicle_id": f"VEH_{i // 2}",  # paired records share vehicle_id
                "component": comp,
                "brand_tier": tier,
                "severity_level": sev,
                "damage_area_ratio": area,
                "num_blended_panels": n_panels,
                "invoice_inr": round(true_inr * max(noise, 0.75), 2),
            }
        )
    return pd.DataFrame(rows)


def test_residual_catalog_pricer_fit_predict_cqr_intervals():
    df = _make_synthetic_invoice_df(80)
    pricer = ResidualCatalogPricer(alpha=0.10, random_state=42)
    report = pricer.evaluate_grouped_cv(df, target_col="invoice_inr", group_col="vehicle_id", n_splits=4)
    assert report["n_splits"] == 4
    assert report["group_leakage_count"] == 0
    assert report["r2"] > 0.75
    assert report["empirical_coverage"] >= 0.75

    pricer.fit(df, target_col="invoice_inr", group_col="vehicle_id")
    preds = pricer.predict(df.iloc[:6])
    assert len(preds) == 6
    assert (preds["lower_inr"] <= preds["predicted_cost_inr"]).all()
    assert (preds["predicted_cost_inr"] <= preds["upper_inr"]).all()
    assert (preds["base_catalog_inr"] > 0).all()


def test_residual_pricer_rejects_non_positive_targets():
    df = _make_synthetic_invoice_df(20)
    df.loc[0, "invoice_inr"] = -10.0
    pricer = ResidualCatalogPricer()
    with pytest.raises(ValueError, match="positive"):
        pricer.fit(df, target_col="invoice_inr", group_col="vehicle_id")
