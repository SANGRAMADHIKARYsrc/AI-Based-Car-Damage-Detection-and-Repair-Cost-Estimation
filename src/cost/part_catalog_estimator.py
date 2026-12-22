"""
CarDekho INR Spare Parts Catalog Cost Estimator.

Maps visual damage detections (component, damage type, DSI severity) and
vehicle metadata (make, model, year, body style) against the Indian OEM/OES
spare-parts catalog in ``data/processed/cardekho_part_prices_inr.csv`` to
produce transparent, part-wise and total repair cost estimates in INR.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.component.ontology import COMPONENT_COST_WEIGHTS
from src.cost.feature_engineering import categorize_brand
from src.severity.dsi import compute_instance_dsi

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CATALOG_PATH = REPO_ROOT / "data" / "processed" / "cardekho_part_prices_inr.csv"

MAKE_ALIASES: Dict[str, str] = {
    "MARUTI": "Maruti Suzuki",
    "MARUTI SUZUKI": "Maruti Suzuki",
    "SUZUKI": "Maruti Suzuki",
    "MERCEDES": "Mercedes-Benz",
    "MERCEDES-BENZ": "Mercedes-Benz",
    "MERCEDES BENZ": "Mercedes-Benz",
    "VW": "Volkswagen",
    "VOLKSWAGEN": "Volkswagen",
    "CHEVY": "Chevrolet",
    "CHEVROLET": "Chevrolet",
    "SKODA": "Skoda",
    "MAHINDRA": "Mahindra",
    "TATA": "Tata",
    "HYUNDAI": "Hyundai",
    "HONDA": "Honda",
    "TOYOTA": "Toyota",
    "FORD": "Ford",
    "KIA": "Kia",
    "RENAULT": "Renault",
    "NISSAN": "Nissan",
    "FIAT": "Fiat",
    "DATSUN": "Datsun",
    "FORCE": "Force",
    "AUDI": "Audi",
    "BENTLEY": "Bentley",
    "JAGUAR": "Jaguar",
    "PORSCHE": "Porsche",
    "VOLVO": "Volvo",
}

# Physical single-piece exterior panels where repeated hits should not buy two full parts
SINGLE_PIECE_COMPONENTS = {"front_bumper", "rear_bumper", "hood", "roof"}

# Body panels requiring painting & consumables when repaired or replaced
PAINTABLE_COMPONENTS = {
    "front_bumper",
    "rear_bumper",
    "hood",
    "door",
    "fender",
    "quarter_panel",
    "roof",
}

TIER_LABOUR_RATES_INR: Dict[str, float] = {
    "standard": 650.0,
    "economy": 650.0,
    "premium": 950.0,
    "luxury": 1650.0,
}

TIER_PAINT_BASE_INR: Dict[str, float] = {
    "standard": 2800.0,
    "economy": 2800.0,
    "premium": 3800.0,
    "luxury": 6500.0,
}

PANEL_PAINT_FACTOR: Dict[str, float] = {
    "front_bumper": 0.85,
    "rear_bumper": 0.85,
    "fender": 0.80,
    "door": 1.00,
    "hood": 1.25,
    "quarter_panel": 1.15,
    "roof": 1.35,
}

BASE_REPLACE_LABOUR_HOURS: Dict[str, float] = {
    "front_bumper": 2.2,
    "rear_bumper": 2.2,
    "hood": 2.8,
    "door": 3.2,
    "fender": 2.2,
    "quarter_panel": 4.8,
    "roof": 5.5,
    "windshield_glass": 2.0,
    "lamp": 1.4,
    "wheel_tire": 1.5,
}

BASE_REPAIR_LABOUR_HOURS: Dict[str, float] = {
    "front_bumper": 2.0,
    "rear_bumper": 2.0,
    "hood": 2.6,
    "door": 2.8,
    "fender": 2.0,
    "quarter_panel": 3.5,
    "roof": 4.0,
    "windshield_glass": 1.2,
    "lamp": 1.0,
    "wheel_tire": 1.4,
}

# Fallback global median part prices (INR) used only if CSV cannot be loaded
STATIC_FALLBACK_PART_PRICES_INR: Dict[str, float] = {
    "front_bumper": 2446.0,
    "rear_bumper": 3300.0,
    "hood": 5457.0,
    "door": 7682.0,
    "fender": 2201.0,
    "quarter_panel": 8780.0,
    "roof": 9877.0,
    "windshield_glass": 4165.0,
    "lamp": 4490.0,
    "wheel_tire": 6375.0,
}

TIER_STATIC_MULTIPLIER: Dict[str, float] = {
    "standard": 1.0,
    "economy": 1.0,
    "premium": 1.35,
    "luxury": 4.5,
}

GST_RATE = 0.18
MULTI_PANEL_PAINT_BLEND_DISCOUNT = 0.20


def _clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _safe_float(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        parsed = float(value)
        return None if np.isnan(parsed) else parsed
    except (TypeError, ValueError):
        return None


def _resolve_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    candidate = REPO_ROOT / path
    return candidate if candidate.exists() else path


class PartCatalogCostEstimator:
    """Estimates part-wise and vehicle-level INR repair costs from CarDekho spare part prices."""

    def __init__(self, catalog_path: str | Path = DEFAULT_CATALOG_PATH):
        self.catalog_path = _resolve_path(catalog_path)
        self.df = pd.DataFrame()
        self.tagged_df = pd.DataFrame()
        self.make_lookup: Dict[str, str] = {}
        self.models_by_make: Dict[str, List[str]] = {}
        self._load_catalog()

    def _load_catalog(self) -> None:
        if not self.catalog_path.exists():
            logger.warning("CarDekho part catalog not found at %s; using static fallback prices.", self.catalog_path)
            return

        df = pd.read_csv(self.catalog_path)
        df["part_price_inr"] = pd.to_numeric(df["part_price_inr"], errors="coerce")
        df["make_clean"] = df["make"].map(_clean_text)
        df["model_clean"] = df["model_or_generation"].map(_clean_text)
        df["component_clean"] = df["component_id"].map(_clean_text)
        df["part_name_clean"] = df["part_name"].map(_clean_text)
        df["is_with_paint_artifact"] = df["part_name_clean"].str.contains(
            r"\(\s*with\s+paint\s*\)", case=False, regex=True
        )
        df["brand_tier"] = df["make_clean"].map(categorize_brand)

        self.df = df
        self.tagged_df = df[
            (df["component_clean"] != "") & df["part_price_inr"].notna() & (df["part_price_inr"] > 0)
        ].copy()

        # Build canonical make lookup + make -> sorted models map
        for make_name in sorted(df["make_clean"].dropna().unique()):
            if not make_name:
                continue
            self.make_lookup[make_name.upper()] = make_name
            models = sorted(
                m for m in df.loc[df["make_clean"] == make_name, "model_clean"].unique() if m
            )
            self.models_by_make[make_name] = models

        logger.info(
            "Loaded CarDekho part catalog: %d rows (%d tagged component rows across %d makes).",
            len(self.df),
            len(self.tagged_df),
            len(self.models_by_make),
        )

    def get_catalog_vehicles(self) -> Dict[str, List[str]]:
        """Return mapping of catalog Make -> sorted list of Model/Generation names."""
        return {make: list(models) for make, models in self.models_by_make.items()}

    def _canonicalize_make(self, raw_make: Any) -> Tuple[Optional[str], str]:
        cleaned = _clean_text(raw_make)
        if not cleaned:
            return None, "economy"
        upper = cleaned.upper()
        tier = categorize_brand(upper)
        if upper in self.make_lookup:
            return self.make_lookup[upper], tier
        alias = MAKE_ALIASES.get(upper)
        if alias and alias.upper() in self.make_lookup:
            return self.make_lookup[alias.upper()], tier
        # Prefix / token fallback
        for key, canonical in self.make_lookup.items():
            if upper == key or upper in key or key in upper:
                return canonical, tier
        return None, tier

    def _match_model(self, canonical_make: Optional[str], raw_model: Any, year: Optional[int] = None) -> Optional[str]:
        cleaned = _clean_text(raw_model)
        if not canonical_make or not cleaned:
            return None
        models = self.models_by_make.get(canonical_make, [])
        if not models:
            return None

        target = cleaned.lower()
        # 1. Exact case-insensitive match
        for m in models:
            if m.lower() == target:
                return m

        # 2. Prefix or token match (e.g. "Creta" -> "Creta 2015-2020", "Baleno" -> "Baleno 2015-2022")
        candidates = [
            m for m in models
            if m.lower().startswith(target + " ")
            or re.search(rf"\b{re.escape(target)}\b", m.lower())
            or target in m.lower()
        ]
        if not candidates:
            return None
        if len(candidates) == 1 or year is None:
            return candidates[0]

        # Prefer candidate whose year span in name covers the input year
        for m in candidates:
            span = re.search(r"(\d{4})\s*-\s*(\d{4}|present)", m.lower())
            if span:
                start_y = int(span.group(1))
                end_y = 2030 if span.group(2) == "present" else int(span.group(2))
                if start_y <= year <= end_y:
                    return m
        return candidates[0]

    @staticmethod
    def _select_best_rows(
        subset: pd.DataFrame,
        component: str,
        copart_sector: Optional[str] = None,
    ) -> pd.DataFrame:
        if subset.empty:
            return subset

        # Avoid "( With Paint )" scraper artifacts unless no unpainted parts exist
        unpainted = subset[~subset["is_with_paint_artifact"]]
        working = unpainted if not unpainted.empty else subset

        sector = _clean_text(copart_sector).upper()
        names = working["part_name_clean"].str.lower()

        if component == "lamp":
            is_rear = "REAR" in sector
            if is_rear:
                tail = working[names.str.contains("tail", na=False)]
                if not tail.empty:
                    return tail
            main_lights = working[names.str.contains("head", na=False) & ~names.str.contains("fog", na=False)]
            if not main_lights.empty:
                return main_lights
            non_fog = working[~names.str.contains("fog", na=False)]
            if not non_fog.empty:
                return non_fog

        elif component == "windshield_glass":
            if "REAR" in sector:
                rear_glass = working[names.str.contains("rear", na=False)]
                if not rear_glass.empty:
                    return rear_glass
            front_glass = working[names.str.contains("front", na=False)]
            if not front_glass.empty:
                return front_glass

        return working

    def _aggregate_price(self, rows: pd.DataFrame) -> Dict[str, Any]:
        prices = rows["part_price_inr"].astype(float)
        median_price = float(np.median(prices))
        # Choose row closest to the median as representative metadata
        idx = (prices - median_price).abs().idxmin()
        rep = rows.loc[idx]
        return {
            "listed_part_price_inr": round(median_price, 2),
            "catalog_part_name": _clean_text(rep.get("part_name_clean")) or "OEM Spare Part",
            "oem_part_number": _clean_text(rep.get("oem_part_number")) or None,
            "part_key": _clean_text(rep.get("part_key")) or None,
            "matched_make": _clean_text(rep.get("make_clean")) or None,
            "matched_model": _clean_text(rep.get("model_clean")) or None,
            "row_override": rep,
        }

    def _lookup_direct_component(
        self,
        component: str,
        canonical_make: Optional[str],
        matched_model: Optional[str],
        brand_tier: str,
        copart_sector: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if self.tagged_df.empty:
            return None

        comp_rows = self.tagged_df[self.tagged_df["component_clean"] == component]
        if comp_rows.empty:
            return None

        # 1. Exact make + model
        if canonical_make and matched_model:
            exact = comp_rows[
                (comp_rows["make_clean"] == canonical_make)
                & (comp_rows["model_clean"] == matched_model)
            ]
            if not exact.empty:
                picked = self._select_best_rows(exact, component, copart_sector)
                res = self._aggregate_price(picked)
                res["price_source"] = "exact_make_model"
                return res

        # 2. Same make median across models
        if canonical_make:
            make_rows = comp_rows[comp_rows["make_clean"] == canonical_make]
            if not make_rows.empty:
                picked = self._select_best_rows(make_rows, component, copart_sector)
                res = self._aggregate_price(picked)
                res["price_source"] = "make_median"
                return res

        # 3. Same brand tier median
        tier_rows = comp_rows[comp_rows["brand_tier"] == brand_tier]
        if not tier_rows.empty:
            picked = self._select_best_rows(tier_rows, component, copart_sector)
            res = self._aggregate_price(picked)
            res["price_source"] = "tier_median"
            return res

        # 4. Global CSV median scaled by brand tier ratio
        picked = self._select_best_rows(comp_rows, component, copart_sector)
        res = self._aggregate_price(picked)
        scale = TIER_STATIC_MULTIPLIER.get(brand_tier, 1.0)
        res["listed_part_price_inr"] = round(res["listed_part_price_inr"] * scale, 2)
        res["price_source"] = "global_tier_scaled"
        return res

    def resolve_part_price(
        self,
        component: str,
        make: Any,
        model: Any = None,
        year: Optional[int] = None,
        copart_sector: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resolve listed INR spare part price using catalog hierarchy and ontology scaling."""
        comp = _clean_text(component).lower() or "door"
        canonical_make, brand_tier = self._canonicalize_make(make)
        matched_model = self._match_model(canonical_make, model, year=year)

        direct = self._lookup_direct_component(
            component=comp,
            canonical_make=canonical_make,
            matched_model=matched_model,
            brand_tier=brand_tier,
            copart_sector=copart_sector,
        )
        if direct is not None:
            direct["brand_tier"] = brand_tier
            return direct

        # Unlisted component in CSV (e.g. quarter_panel, roof): scale from anchor panel using ontology weights
        target_weight = COMPONENT_COST_WEIGHTS.get(comp, 1.3)
        for anchor in ("door", "fender", "hood", "front_bumper"):
            anchor_res = self._lookup_direct_component(
                component=anchor,
                canonical_make=canonical_make,
                matched_model=matched_model,
                brand_tier=brand_tier,
                copart_sector=copart_sector,
            )
            if anchor_res is not None:
                anchor_weight = COMPONENT_COST_WEIGHTS.get(anchor, 1.2)
                scaled_price = round(anchor_res["listed_part_price_inr"] * (target_weight / anchor_weight), 2)
                return {
                    "listed_part_price_inr": scaled_price,
                    "catalog_part_name": f"{comp.replace('_', ' ').title()} (Scaled from {anchor})",
                    "oem_part_number": None,
                    "part_key": None,
                    "matched_make": anchor_res.get("matched_make"),
                    "matched_model": anchor_res.get("matched_model"),
                    "price_source": f"ontology_scaled_{anchor}_{anchor_res['price_source']}",
                    "brand_tier": brand_tier,
                    "row_override": None,
                }

        # Last-resort static fallback
        base_price = STATIC_FALLBACK_PART_PRICES_INR.get(comp, 4500.0) * TIER_STATIC_MULTIPLIER.get(brand_tier, 1.0)
        return {
            "listed_part_price_inr": round(base_price, 2),
            "catalog_part_name": f"{comp.replace('_', ' ').title()} (Static Fallback)",
            "oem_part_number": None,
            "part_key": None,
            "matched_make": canonical_make,
            "matched_model": matched_model,
            "price_source": "static_fallback",
            "brand_tier": brand_tier,
            "row_override": None,
        }

    @staticmethod
    def determine_repair_action(damage_type: str, component: str, dsi_score: float) -> str:
        """Select replace, repair_and_repaint, or repaint_polish based on damage physics and DSI."""
        dt = _clean_text(damage_type).lower()
        comp = _clean_text(component).lower()
        dsi_norm = float(dsi_score) / 100.0 if float(dsi_score) > 1.0 else float(dsi_score)

        if dt in {"shattered_glass", "broken_lamp", "severe_deformation"}:
            return "replace"
        if comp in {"windshield_glass", "lamp", "wheel_tire"} and (dt in {"crack", "shattered_glass", "broken_lamp"} or dsi_norm >= 0.45):
            return "replace"
        if dsi_norm >= 0.65:
            return "replace"
        if dt == "crack" and dsi_norm >= 0.48:
            return "replace"
        if dt == "scratch" and dsi_norm < 0.45 and comp not in {"windshield_glass", "lamp", "wheel_tire"}:
            return "repaint_polish"
        return "repair_and_repaint"

    def _estimate_single_part(
        self,
        det: Dict[str, Any],
        make: Any,
        model: Any,
        year: Optional[int],
        body_style: str,
        already_replaced_single_pieces: set[str],
        already_painted_single_pieces: set[str],
    ) -> Dict[str, Any]:
        damage_type = _clean_text(det.get("damage_type", "dent")).lower() or "dent"
        component = _clean_text(det.get("component", "door")).lower() or "door"
        norm_area = float(det.get("norm_area", 0.05) or 0.05)
        conf = float(det.get("confidence", 0.85) or 0.85)

        if "dsi_score" in det and det["dsi_score"] is not None:
            dsi_score = float(det["dsi_score"])
            dsi_norm = dsi_score / 100.0 if dsi_score > 1.0 else dsi_score
            severity_grade = _clean_text(det.get("severity_grade")) or (
                "minor" if dsi_norm < 0.40 else ("moderate" if dsi_norm < 0.65 else "severe")
            )
        else:
            dsi_res = compute_instance_dsi(damage_type, component, norm_area, conf)
            dsi_score = float(dsi_res["dsi_score"])
            severity_grade = dsi_res["severity_grade"]

        lookup = self.resolve_part_price(
            component=component,
            make=make,
            model=model,
            year=year,
            copart_sector=det.get("copart_sector"),
        )
        brand_tier = lookup["brand_tier"]
        listed_price = float(lookup["listed_part_price_inr"])
        row_override = lookup.get("row_override")

        # Allow CSV row-level action override only when populated by exact row
        override_action = (
            _clean_text(row_override.get("repair_action")).lower()
            if row_override is not None and lookup["price_source"] == "exact_make_model"
            else ""
        )
        repair_action = override_action or self.determine_repair_action(damage_type, component, dsi_score)

        # Single-piece deduplication: avoid charging two OEM bumpers/hoods/roofs on the same vehicle
        deduplicated = False
        if repair_action == "replace":
            if component in SINGLE_PIECE_COMPONENTS and component in already_replaced_single_pieces:
                part_cost_inr = 0.0
                deduplicated = True
            else:
                part_cost_inr = listed_price
                if component in SINGLE_PIECE_COMPONENTS:
                    already_replaced_single_pieces.add(component)
        else:
            part_cost_inr = 0.0

        # Body-style shop multiplier (SUV / Van slightly heavier panels & masking)
        body_upper = _clean_text(body_style).upper()
        body_mult = 1.10 if any(k in body_upper for k in ("SUV", "TRUCK", "PICKUP", "VAN", "UTILITY")) else 1.0

        dsi_norm = dsi_score / 100.0 if dsi_score > 1.0 else dsi_score
        labour_rate = round(TIER_LABOUR_RATES_INR.get(brand_tier, 650.0) * body_mult, 2)
        if repair_action == "replace":
            base_hours = BASE_REPLACE_LABOUR_HOURS.get(component, 2.5)
            labour_hours = round(base_hours * (1.0 + 0.20 * dsi_norm), 2)
        elif repair_action == "repair_and_repaint":
            base_hours = BASE_REPAIR_LABOUR_HOURS.get(component, 2.2)
            labour_hours = round(base_hours * (0.85 + 0.55 * dsi_norm), 2)
        else:
            labour_hours = round(max(0.8, 0.8 + 1.0 * min(dsi_norm, 0.45)), 2)

        if deduplicated:
            labour_hours = round(labour_hours * 0.4, 2)

        # Respect populated CSV overrides if present on exact match
        if row_override is not None and lookup["price_source"] == "exact_make_model":
            csv_hours = _safe_float(row_override.get("labour_hours"))
            csv_rate = _safe_float(row_override.get("labour_rate_inr_per_hour"))
            if csv_hours is not None and csv_hours >= 0:
                labour_hours = round(csv_hours, 2)
            if csv_rate is not None and csv_rate > 0:
                labour_rate = round(csv_rate, 2)

        labour_cost_inr = round(labour_hours * labour_rate, 2)

        if component in PAINTABLE_COMPONENTS:
            if component in SINGLE_PIECE_COMPONENTS and component in already_painted_single_pieces:
                paint_cost_inr = 0.0
            else:
                paint_base = TIER_PAINT_BASE_INR.get(brand_tier, 2800.0) * PANEL_PAINT_FACTOR.get(component, 1.0) * body_mult
                action_paint_factor = 0.50 if repair_action == "repaint_polish" else 1.0
                paint_cost_inr = round(paint_base * action_paint_factor, 2)
                if component in SINGLE_PIECE_COMPONENTS:
                    already_painted_single_pieces.add(component)
        else:
            paint_cost_inr = 0.0

        other_charges_inr = 0.0
        if row_override is not None and lookup["price_source"] == "exact_make_model":
            csv_paint = _safe_float(row_override.get("paint_material_cost_inr"))
            csv_other = _safe_float(row_override.get("other_charges_inr"))
            if csv_paint is not None and csv_paint >= 0:
                paint_cost_inr = round(csv_paint, 2)
            if csv_other is not None and csv_other >= 0:
                other_charges_inr = round(csv_other, 2)

        subtotal_inr = part_cost_inr + labour_cost_inr + paint_cost_inr + other_charges_inr
        tax_inr = round(subtotal_inr * GST_RATE, 2)
        total_inr = round(subtotal_inr + tax_inr, 2)

        if row_override is not None and lookup["price_source"] == "exact_make_model":
            csv_total = _safe_float(row_override.get("estimated_total_repair_cost_inr"))
            csv_tax = _safe_float(row_override.get("tax_inr"))
            if csv_tax is not None and csv_tax >= 0:
                tax_inr = round(csv_tax, 2)
                total_inr = round(subtotal_inr + tax_inr, 2)
            if csv_total is not None and csv_total > 0:
                total_inr = round(csv_total, 2)

        return {
            "component": component,
            "damage_type": damage_type,
            "dsi_score": round(dsi_score, 4),
            "severity_grade": severity_grade,
            "repair_action": repair_action,
            "catalog_part_name": lookup["catalog_part_name"],
            "oem_part_number": lookup["oem_part_number"],
            "matched_make": lookup["matched_make"],
            "matched_model": lookup["matched_model"],
            "price_source": lookup["price_source"],
            "listed_part_price_inr": round(listed_price, 2),
            "part_cost_inr": round(part_cost_inr, 2),
            "deduplicated_same_part": deduplicated,
            "labour_hours": labour_hours,
            "labour_rate_inr_per_hour": labour_rate,
            "labour_cost_inr": labour_cost_inr,
            "paint_material_cost_inr": paint_cost_inr,
            "paint_blend_discount_inr": 0.0,
            "other_charges_inr": other_charges_inr,
            "tax_inr": tax_inr,
            "estimated_total_repair_cost_inr": total_inr,
            "_csv_total_override": bool(
                row_override is not None
                and lookup["price_source"] == "exact_make_model"
                and (
                    (_safe_float(row_override.get("paint_material_cost_inr")) is not None)
                    or (_safe_float(row_override.get("estimated_total_repair_cost_inr")) or 0.0) > 0
                )
            ),
        }

    def estimate_damage_cost_inr(
        self,
        image_detections: List[Dict[str, Any]],
        vehicle_metadata: Dict[str, Any],
        body_style: str = "SEDAN",
    ) -> Dict[str, Any]:
        """Compute part-wise and aggregated vehicle repair cost estimate in INR."""
        make = vehicle_metadata.get("make", "TOYOTA")
        model = vehicle_metadata.get("model") or vehicle_metadata.get("model_or_generation")
        year_val = vehicle_metadata.get("year")
        try:
            year = int(year_val) if year_val is not None else None
        except (TypeError, ValueError):
            year = None

        canonical_make, brand_tier = self._canonicalize_make(make)
        matched_model = self._match_model(canonical_make, model, year=year)

        if not image_detections:
            return {
                "estimated_cost_inr": 0.0,
                "confidence_interval_90_inr": {
                    "lower_bound": 0.0,
                    "upper_bound": 0.0,
                    "interval_width": 0.0,
                },
                "cost_breakdown_inr": {
                    "parts_total_inr": 0.0,
                    "labour_total_inr": 0.0,
                    "paint_total_inr": 0.0,
                    "paint_blend_discount_total_inr": 0.0,
                    "other_charges_inr": 0.0,
                    "tax_gst_inr": 0.0,
                },
                "part_wise_costs": [],
                "catalog_match_summary": {
                    "catalog_loaded": not self.df.empty,
                    "catalog_rows": int(len(self.df)),
                    "requested_make": _clean_text(make) or "UNKNOWN",
                    "requested_model": _clean_text(model) or None,
                    "matched_make": canonical_make,
                    "matched_model": matched_model,
                    "brand_tier": brand_tier,
                    "exact_model_matches": 0,
                    "fallback_matches": 0,
                },
            }

        replaced_single_pieces: set[str] = set()
        painted_single_pieces: set[str] = set()

        # Process more severe detections first so deduplicated single-piece parts apply to worst damage
        ordered_indices = sorted(
            range(len(image_detections)),
            key=lambda i: float(image_detections[i].get("norm_area", 0.0) or 0.0),
            reverse=True,
        )
        part_results: List[Optional[Dict[str, Any]]] = [None] * len(image_detections)

        for idx in ordered_indices:
            part_results[idx] = self._estimate_single_part(
                det=image_detections[idx],
                make=make,
                model=model,
                year=year,
                body_style=body_style,
                already_replaced_single_pieces=replaced_single_pieces,
                already_painted_single_pieces=painted_single_pieces,
            )

        part_wise_costs = [p for p in part_results if p is not None]

        # Multi-panel paint-blend discount: painting >=2 distinct panels in one booth visit shares clearcoat/prep
        paintable_indices = [
            idx
            for idx, p in enumerate(part_wise_costs)
            if p["paint_material_cost_inr"] > 0.0 and not p.pop("_csv_total_override", False)
        ]
        for p in part_wise_costs:
            p.pop("_csv_total_override", None)

        distinct_paint_comps = {part_wise_costs[idx]["component"] for idx in paintable_indices}
        if len(distinct_paint_comps) >= 2:
            # Keep the highest paint-cost panel at 100%; discount secondary distinct panels by 20%
            primary_idx = max(paintable_indices, key=lambda i: part_wise_costs[i]["paint_material_cost_inr"])
            for idx in paintable_indices:
                if idx == primary_idx:
                    continue
                p = part_wise_costs[idx]
                discount = round(p["paint_material_cost_inr"] * MULTI_PANEL_PAINT_BLEND_DISCOUNT, 2)
                if discount <= 0.0:
                    continue
                p["paint_blend_discount_inr"] = discount
                p["paint_material_cost_inr"] = round(p["paint_material_cost_inr"] - discount, 2)
                subtotal = p["part_cost_inr"] + p["labour_cost_inr"] + p["paint_material_cost_inr"] + p["other_charges_inr"]
                p["tax_inr"] = round(subtotal * GST_RATE, 2)
                p["estimated_total_repair_cost_inr"] = round(subtotal + p["tax_inr"], 2)

        parts_total = round(sum(p["part_cost_inr"] for p in part_wise_costs), 2)
        labour_total = round(sum(p["labour_cost_inr"] for p in part_wise_costs), 2)
        paint_total = round(sum(p["paint_material_cost_inr"] for p in part_wise_costs), 2)
        blend_discount_total = round(sum(p["paint_blend_discount_inr"] for p in part_wise_costs), 2)
        other_total = round(sum(p["other_charges_inr"] for p in part_wise_costs), 2)
        tax_total = round(sum(p["tax_inr"] for p in part_wise_costs), 2)
        grand_total = round(sum(p["estimated_total_repair_cost_inr"] for p in part_wise_costs), 2)

        exact_count = sum(1 for p in part_wise_costs if p["price_source"] == "exact_make_model")
        fallback_count = len(part_wise_costs) - exact_count

        # Uncertainty band widens smoothly when catalog pricing relies on fallbacks
        if fallback_count == 0:
            low_factor, high_factor = 0.88, 1.15
        elif exact_count > 0:
            low_factor, high_factor = 0.85, 1.20
        else:
            low_factor, high_factor = 0.80, 1.25

        lower_inr = round(grand_total * low_factor, 2)
        upper_inr = round(grand_total * high_factor, 2)

        return {
            "estimated_cost_inr": grand_total,
            "confidence_interval_90_inr": {
                "lower_bound": lower_inr,
                "upper_bound": upper_inr,
                "interval_width": round(upper_inr - lower_inr, 2),
            },
            "cost_breakdown_inr": {
                "parts_total_inr": parts_total,
                "labour_total_inr": labour_total,
                "paint_total_inr": paint_total,
                "paint_blend_discount_total_inr": blend_discount_total,
                "other_charges_inr": other_total,
                "tax_gst_inr": tax_total,
            },
            "part_wise_costs": part_wise_costs,
            "catalog_match_summary": {
                "catalog_loaded": not self.df.empty,
                "catalog_rows": int(len(self.df)),
                "requested_make": _clean_text(make) or "UNKNOWN",
                "requested_model": _clean_text(model) or None,
                "matched_make": canonical_make,
                "matched_model": matched_model,
                "brand_tier": brand_tier,
                "exact_model_matches": exact_count,
                "fallback_matches": fallback_count,
            },
        }
