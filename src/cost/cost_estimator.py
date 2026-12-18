"""Phase 9 — Production Cost Estimator Inference Engine.

Provides an end-to-end interface:
Takes raw visual damage detections (bounding boxes, classes, components, severity)
and vehicle metadata, extracts features, queries the champion regression model,
computes 90% prediction intervals, and returns formatted inspection results.
"""

import json
import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Compatibility alias for scikit-learn Cython unpickling
try:
    import sklearn._loss._loss
    sys.modules["_loss"] = sklearn._loss._loss
except ImportError:
    pass

from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from src.cost.conformal import apply_cqr_intervals
from src.cost.feature_engineering import extract_cost_features_from_visual_pipeline


class RepairCostEstimator:
    """End-to-end inference engine for repair cost estimation."""

    def __init__(
        self,
        model_path: str = "models/cost/best_cost_model.joblib",
        quantile_path: str = "models/cost/quantile_models.joblib",
        preprocessor_path: str = "data/processed/cost_preprocessor.joblib",
        catalog_path: str = "data/processed/cardekho_part_prices_inr.csv",
        cqr_calibrator_path: str = "models/cost/cqr_calibrator.joblib",
    ):
        self.model_path = Path(model_path)
        self.quantile_path = Path(quantile_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.cqr_calibrator_path = Path(cqr_calibrator_path)
        from src.cost.part_catalog_estimator import PartCatalogCostEstimator
        self.catalog_estimator = PartCatalogCostEstimator(catalog_path=catalog_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Champion cost model not found at: {self.model_path}")

        self.model = joblib.load(self.model_path)
        self.quantiles = (
            joblib.load(self.quantile_path) if self.quantile_path.exists() else None
        )
        self.cqr_calibrator = (
            joblib.load(self.cqr_calibrator_path) if self.cqr_calibrator_path.exists() else None
        )
        self.preprocessor = joblib.load(self.preprocessor_path)

    def predict(
        self,
        image_detections: List[Dict[str, Any]],
        vehicle_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Estimate repair cost from visual detections and vehicle attributes.

        Parameters:
        -----------
        image_detections : List of dicts
            Each with keys: 'damage_type', 'component', 'norm_area', 'confidence'
        vehicle_metadata : Dict
            Keys: 'year', 'make', 'bodyStyle', 'drivetrain', 'runsDrives'

        Returns:
        --------
        Dict with predicted_cost, interval_90_lower, interval_90_upper, DSI, etc.
        """
        # 1. Feature extraction
        feature_dict = extract_cost_features_from_visual_pipeline(
            image_detections, vehicle_metadata
        )
        feat_df = pd.DataFrame([feature_dict])

        # 2. Preprocessing
        X = self.preprocessor.transform(feat_df)

        # 3. Model prediction (log target -> dollar)
        pred_log = float(self.model.predict(X)[0])
        pred_dollar = float(np.expm1(pred_log))

        # 4. Uncertainty Intervals (Split CQR when calibrator is available)
        abstain_for_review = False
        calibration_method = "uncalibrated_quantile"
        if self.quantiles:
            q05_raw = float(np.maximum(0.0, np.expm1(self.quantiles["q_5"].predict(X)[0])))
            q95_raw = float(np.maximum(0.0, np.expm1(self.quantiles["q_95"].predict(X)[0])))
            if self.cqr_calibrator is not None:
                cqr_out = apply_cqr_intervals(
                    np.array([q05_raw]),
                    np.array([q95_raw]),
                    self.cqr_calibrator,
                    point_pred=np.array([pred_dollar]),
                    abstain_rel_width=2.5,
                )
                lower = float(min(cqr_out["lower"][0], pred_dollar))
                upper = float(max(cqr_out["upper"][0], pred_dollar))
                abstain_for_review = bool(cqr_out["abstain"][0])
                calibration_method = f"split_cqr_{self.cqr_calibrator.get('space', 'log')}"
            else:
                lower = float(min(q05_raw, pred_dollar))
                upper = float(max(q95_raw, pred_dollar))
        else:
            # Fallback 20% margin
            lower = pred_dollar * 0.80
            upper = pred_dollar * 1.25
            calibration_method = "heuristic_margin"

        # 5. Determine primary cost driver
        primary_driver = (
            f"{feature_dict['brand_tier'].capitalize()} brand with "
            f"{feature_dict['primary_damage_clean'].lower()} damage on "
            f"{feature_dict['visual_primary_component']}"
        )

        return {
            "estimated_cost_usd": round(pred_dollar, 2),
            **self.catalog_estimator.estimate_damage_cost_inr(
                image_detections=image_detections,
                vehicle_metadata=vehicle_metadata,
                body_style=feature_dict["body_style_clean"],
            ),
            "confidence_interval_90_usd": {
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "interval_width": round(upper - lower, 2),
                "calibration_method": calibration_method,
                "abstain_for_review": abstain_for_review,
            },
            "visual_summary": {
                "damage_count": feature_dict["visual_damage_count"],
                "damaged_area_ratio_pct": round(feature_dict["visual_damaged_area_ratio"] * 100, 2),
                "dsi_score": feature_dict["visual_dsi"],
                "severity_grade": ["minor", "moderate", "severe"][feature_dict["visual_severity_grade"]],
                "primary_component": feature_dict["visual_primary_component"],
                "primary_damage_sector": feature_dict["primary_damage_clean"],
            },
            "vehicle_summary": {
                "year": vehicle_metadata.get("year", 2020),
                "age_years": feature_dict["vehicle_age"],
                "make": vehicle_metadata.get("make", "TOYOTA"),
                "model": vehicle_metadata.get("model") or vehicle_metadata.get("model_or_generation"),
                "brand_tier": feature_dict["brand_tier"],
                "body_style": feature_dict["body_style_clean"],
                "operable": bool(feature_dict["is_operable"]),
            },
            "primary_cost_driver": primary_driver,
        }
