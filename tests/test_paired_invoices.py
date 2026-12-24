"""TDD tests for Step 3 paired-invoice P0-P4 benchmark, vehicle bootstrap, Split CQR rank guard & EXIF scrub."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_paired_invoices(n_vehicles: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    comps = ["front_bumper", "rear_bumper", "door", "hood", "fender"]
    tiers = ["standard", "premium"]
    for v_idx in range(n_vehicles):
        comp = comps[v_idx % len(comps)]
        tier = tiers[v_idx % len(tiers)]
        sev = int(rng.integers(0, 3))
        area = float(rng.uniform(0.03, 0.35))
        n_panels = 1 if sev == 0 else int(rng.integers(1, 3))
        # Generate signal where true cost genuinely depends on visual severity/area + minor noise
        from src.cost.residual_pricing import compute_base_catalog_inr

        base = compute_base_catalog_inr(
            {
                "component": comp,
                "brand_tier": tier,
                "severity_level": sev,
                "damage_area_ratio": area,
                "num_blended_panels": n_panels,
            }
        )
        invoice = base * float(np.exp(0.18 * sev + 0.35 * area + rng.normal(0.0, 0.04)))
        rows.append(
            {
                "event_id": f"EVT_{v_idx:03d}",
                "vehicle_id": f"VEH_{v_idx // 2:03d}",  # 2 events per vehicle to test group splits
                "workshop_code": f"WS_{v_idx % 2}",
                "make": "Maruti" if tier == "standard" else "Honda",
                "model": "Swift" if tier == "standard" else "City",
                "year": 2019 + (v_idx % 5),
                "region": "North",
                "brand_tier": tier,
                "component": comp,
                "severity_level": sev,
                "damage_area_ratio": area,
                "num_blended_panels": n_panels,
                "invoice_inr": round(float(invoice), 2),
            }
        )
    return pd.DataFrame(rows)


def test_paired_invoice_p0_to_p4_and_vehicle_bootstrap():
    from src.cost.evaluate_paired_invoices import evaluate_paired_invoice_benchmark

    df = _make_synthetic_paired_invoices(n_vehicles=36)
    res = evaluate_paired_invoice_benchmark(df, n_splits=4, n_bootstrap=100, random_state=42, cb_iterations=35)

    assert set(["P0", "P1", "P2", "P3", "P4"]).issubset(res["models"].keys())
    assert res["group_leakage_count"] == 0
    assert res["models"]["P4"]["mae_inr"] < res["models"]["P2"]["mae_inr"]
    diff = res["paired_bootstrap_p4_minus_p3"]
    assert "mean_abs_error_diff_inr" in diff
    assert "ci95_low_inr" in diff and "ci95_high_inr" in diff
    assert isinstance(diff["is_inconclusive"], bool)


def test_split_cqr_finite_sample_rank_guard():
    from src.cost.evaluate_paired_invoices import fit_split_cqr_intervals

    cal_true = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])  # n_cal=5 -> ceil(0.9*6)=6 > 5 -> non-finite!
    cal_lo = cal_true - 200.0
    cal_hi = cal_true + 200.0
    res_small = fit_split_cqr_intervals(cal_true, cal_lo, cal_hi, cal_lo, cal_hi, alpha=0.10)
    assert res_small["finite_interval"] is False

    n = 30
    cal_true_big = np.linspace(1000.0, 10000.0, n)
    res_ok = fit_split_cqr_intervals(
        cal_true_big,
        cal_true_big - 100.0,
        cal_true_big + 100.0,
        cal_true_big - 100.0,
        cal_true_big + 100.0,
        alpha=0.10,
    )
    assert res_ok["finite_interval"] is True
    assert res_ok["order_rank_1based"] == math.ceil(0.90 * (n + 1))


def test_strip_exif_and_write_template(tmp_path: Path):
    from src.cost.evaluate_paired_invoices import strip_image_exif, write_invoice_intake_template

    src = tmp_path / "raw.jpg"
    dst = tmp_path / "clean.jpg"
    img = Image.new("RGB", (64, 64), color=(120, 100, 80))
    exif = img.getexif()
    exif[271] = "TestPhoneMake"
    img.save(src, exif=exif)

    strip_image_exif(src, dst)
    with Image.open(dst) as cleaned:
        assert len(cleaned.getexif()) == 0

    tmpl = tmp_path / "template.csv"
    write_invoice_intake_template(tmpl)
    cols = pd.read_csv(tmpl).columns.tolist()
    for required in ("event_id", "vehicle_id", "workshop_code", "make", "model", "year", "invoice_inr"):
        assert required in cols
