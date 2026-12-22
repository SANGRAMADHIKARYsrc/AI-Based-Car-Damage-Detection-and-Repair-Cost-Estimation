"""Tests for CarDekho INR spare-parts catalog cost estimation integration."""

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.backend.main import app
from src.cost.cost_estimator import RepairCostEstimator
from src.cost.part_catalog_estimator import PartCatalogCostEstimator


class TestPartCatalogCostEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = PartCatalogCostEstimator()
        cls.cost_estimator = RepairCostEstimator()

    def test_catalog_loaded_with_expected_makes(self):
        self.assertEqual(len(self.catalog.df), 2525)
        vehicles = self.catalog.get_catalog_vehicles()
        self.assertEqual(len(vehicles), 22)
        self.assertIn("Maruti Suzuki", vehicles)
        self.assertIn("Honda", vehicles)
        self.assertIn("Civic", vehicles["Honda"])

    def test_exact_make_model_lookup_skips_with_paint_artifact(self):
        # Baleno has Front Bumper (1990) and Front Bumper ( With Paint ) (890); base OEM price should win.
        res = self.catalog.resolve_part_price(
            component="front_bumper",
            make="MARUTI",
            model="Baleno 2015-2022",
        )
        self.assertEqual(res["price_source"], "exact_make_model")
        self.assertEqual(res["matched_make"], "Maruti Suzuki")
        self.assertEqual(res["listed_part_price_inr"], 1990.0)

        civic_hood = self.catalog.resolve_part_price(component="hood", make="Honda", model="Civic")
        self.assertEqual(civic_hood["price_source"], "exact_make_model")
        self.assertEqual(civic_hood["listed_part_price_inr"], 24342.0)

    def test_tier_fallback_and_ontology_scaling(self):
        # BMW is absent from CSV, so it uses luxury tier_median and exceeds Maruti economy prices.
        # BMW is absent from CSV: front_bumper hits luxury tier_median, door hits global_tier_scaled.
        bmw_bumper = self.catalog.resolve_part_price(component="front_bumper", make="BMW")
        maruti_bumper = self.catalog.resolve_part_price(component="front_bumper", make="Maruti Suzuki", model="Swift")
        self.assertEqual(bmw_bumper["price_source"], "tier_median")
        self.assertEqual(bmw_bumper["brand_tier"], "luxury")
        self.assertGreater(bmw_bumper["listed_part_price_inr"], maruti_bumper["listed_part_price_inr"])
        bmw_door = self.catalog.resolve_part_price(component="door", make="BMW")
        maruti_door = self.catalog.resolve_part_price(component="door", make="Maruti Suzuki", model="Swift")
        self.assertEqual(bmw_door["price_source"], "global_tier_scaled")
        self.assertEqual(bmw_door["brand_tier"], "luxury")
        self.assertGreater(bmw_door["listed_part_price_inr"], maruti_door["listed_part_price_inr"])

        # quarter_panel is untagged in CSV and resolves cleanly via ontology scaling.
        qp = self.catalog.resolve_part_price(component="quarter_panel", make="Honda", model="Civic")
        self.assertTrue(qp["price_source"].startswith("ontology_scaled_"))
        self.assertGreater(qp["listed_part_price_inr"], 0)

    def test_action_selection_and_single_piece_deduplication(self):
        minor = self.catalog.estimate_damage_cost_inr(
            image_detections=[{"damage_type": "scratch", "component": "door", "norm_area": 0.02, "confidence": 0.90}],
            vehicle_metadata={"make": "Honda", "model": "Civic", "year": 2020},
        )
        severe = self.catalog.estimate_damage_cost_inr(
            image_detections=[{"damage_type": "severe_deformation", "component": "door", "norm_area": 0.14, "confidence": 0.90}],
            vehicle_metadata={"make": "Honda", "model": "Civic", "year": 2020},
        )
        self.assertEqual(minor["part_wise_costs"][0]["repair_action"], "repaint_polish")
        self.assertEqual(minor["part_wise_costs"][0]["part_cost_inr"], 0.0)
        self.assertEqual(severe["part_wise_costs"][0]["repair_action"], "replace")
        self.assertEqual(
            severe["part_wise_costs"][0]["part_cost_inr"],
            severe["part_wise_costs"][0]["listed_part_price_inr"],
        )
        self.assertGreater(severe["estimated_cost_inr"], minor["estimated_cost_inr"])

        # Two severe hits on front_bumper should charge OEM replacement part cost only once.
        dup_bumper = self.catalog.estimate_damage_cost_inr(
            image_detections=[
                {"damage_type": "severe_deformation", "component": "front_bumper", "norm_area": 0.10, "confidence": 0.92},
                {"damage_type": "severe_deformation", "component": "front_bumper", "norm_area": 0.04, "confidence": 0.85},
            ],
            vehicle_metadata={"make": "Honda", "model": "Civic", "year": 2020},
        )
        part_costs = sorted(p["part_cost_inr"] for p in dup_bumper["part_wise_costs"])
        self.assertEqual(part_costs, [0.0, 2200.0])

    def test_repair_cost_estimator_returns_inr_and_usd_fields(self):
        result = self.cost_estimator.predict(
            image_detections=[
                {"damage_type": "broken_lamp", "component": "lamp", "norm_area": 0.04, "confidence": 0.91},
                {"damage_type": "dent", "component": "front_bumper", "norm_area": 0.06, "confidence": 0.88},
            ],
            vehicle_metadata={"year": 2020, "make": "Honda", "model": "Civic", "bodyStyle": "SEDAN", "runsDrives": "Run & Drive Verified"},
        )
        self.assertGreater(result["estimated_cost_usd"], 0)
        self.assertGreater(result["estimated_cost_inr"], 0)
        ci_inr = result["confidence_interval_90_inr"]
        self.assertLessEqual(ci_inr["lower_bound"], result["estimated_cost_inr"])
        self.assertLessEqual(result["estimated_cost_inr"], ci_inr["upper_bound"])
        self.assertEqual(len(result["part_wise_costs"]), 2)
        self.assertEqual(result["catalog_match_summary"]["matched_make"], "Honda")
        self.assertEqual(result["catalog_match_summary"]["matched_model"], "Civic")
        self.assertGreater(result["cost_breakdown_inr"]["tax_gst_inr"], 0)

    def test_zero_detections_returns_zero_inr(self):
        empty = self.catalog.estimate_damage_cost_inr(
            image_detections=[],
            vehicle_metadata={"make": "Honda", "model": "Civic", "year": 2020},
        )
        self.assertEqual(empty["estimated_cost_inr"], 0.0)
        self.assertEqual(empty["part_wise_costs"], [])

    def test_backend_catalog_endpoint(self):
        client = TestClient(app)
        resp = client.get("/api/catalog/vehicles")
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload["total_rows"], 2525)
        self.assertIn("Maruti Suzuki", payload["makes"])
        self.assertIn("Civic", payload["models_by_make"]["Honda"])

    def test_multi_panel_paint_blend_discount(self):
        door_only = self.catalog.estimate_damage_cost_inr(
            image_detections=[{"damage_type": "dent", "component": "door", "norm_area": 0.05, "confidence": 0.90}],
            vehicle_metadata={"make": "Honda", "model": "Civic", "year": 2020},
        )
        fender_only = self.catalog.estimate_damage_cost_inr(
            image_detections=[{"damage_type": "dent", "component": "fender", "norm_area": 0.04, "confidence": 0.90}],
            vehicle_metadata={"make": "Honda", "model": "Civic", "year": 2020},
        )
        combined = self.catalog.estimate_damage_cost_inr(
            image_detections=[
                {"damage_type": "dent", "component": "door", "norm_area": 0.05, "confidence": 0.90},
                {"damage_type": "dent", "component": "fender", "norm_area": 0.04, "confidence": 0.90},
            ],
            vehicle_metadata={"make": "Honda", "model": "Civic", "year": 2020},
        )
        blend_total = combined["cost_breakdown_inr"]["paint_blend_discount_total_inr"]
        self.assertGreater(blend_total, 0.0)
        self.assertLess(combined["estimated_cost_inr"], door_only["estimated_cost_inr"] + fender_only["estimated_cost_inr"])
        discounts = sorted(p["paint_blend_discount_inr"] for p in combined["part_wise_costs"])
        self.assertEqual(discounts[0], 0.0)
        self.assertGreater(discounts[1], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
