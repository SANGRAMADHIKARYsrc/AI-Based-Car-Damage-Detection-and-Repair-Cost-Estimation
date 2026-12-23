"""Phase 13 — Complete End-to-End Car Damage AI Pipeline.

Unifies all 5 specialized modules:
1. Stage 1: YOLOv8n Damage Localization
2. Stage 2: EfficientNet-B0 Damage Fine-Grained Classification
3. Stage 3: Automotive Component Ontology Identification
4. Stage 4: Damage Severity Assessment (ResNet18 & DSI)
5. Stage 5: Repair Cost & Uncertainty Estimation (HistGradientBoosting & Quantiles)

Produces comprehensive structured inspection reports with annotated visual overlays.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
from PIL import Image
import torch

from src.classification.two_stage_infer import TwoStageDamageDetector
from src.component.identifier import VehicleComponentIdentifier
from src.cost.cost_estimator import RepairCostEstimator
from src.severity.assessor import VehicleSeverityAssessor


class CarDamageAIPipeline:
    """Production End-to-End Car Damage Detection & Cost Estimation Pipeline."""

    def __init__(
        self,
        detector_weights: str = "models/detection/phase_b_yolo26s_seg_p2v2_1024/weights/best.pt",
        classifier_weights: Optional[str] = "models/classification/phase5_damage_classifier/best_classifier.pt",
        severity_weights: str = "models/severity/phase7_severity_model/best_severity_model.pt",
        cost_model_path: str = "models/cost/best_cost_model.joblib",
        quantile_path: str = "models/cost/quantile_models.joblib",
        preprocessor_path: str = "data/processed/cost_preprocessor.joblib",
        device: str = "cuda",
        conf_threshold: float = 0.25,
        use_stage2_classifier: bool = False,
    ):
        self.device = "cuda" if torch.cuda.is_available() and device != "cpu" else "cpu"
        self.use_stage2_classifier = use_stage2_classifier
        det_path = Path(detector_weights)
        if not det_path.exists():
            det_path = REPO_ROOT / detector_weights
        if not det_path.exists():
            det_path = Path("models/detection/phase4_yolov8n_baseline/weights/best.pt")
        self.detector_weights_name = str(det_path)
        print(f"[Pipeline] Initializing Complete Car Damage AI Pipeline on {self.device}...")

        # 1 & 2. Detector (+ Optional Classifier; disabled by default per Phase B kill-switch)
        self.two_stage_detector = TwoStageDamageDetector(
            detector_weights=det_path,
            classifier_weights=Path(classifier_weights) if classifier_weights else None,
            device=self.device,
            conf_threshold=conf_threshold,
            use_classifier=use_stage2_classifier,
        )

        # 3. Component Identifier
        print("[Pipeline] Initializing Component Identification Engine...")
        self.component_identifier = VehicleComponentIdentifier()

        # 4. Severity Assessor
        print("[Pipeline] Initializing Severity Assessor Engine...")
        self.severity_assessor = VehicleSeverityAssessor(
            model_weights=Path(severity_weights),
            device=self.device,
        )

        # 5. Cost Estimator
        print("[Pipeline] Initializing Repair Cost & Uncertainty Estimator...")
        self.cost_estimator = RepairCostEstimator(
            model_path=cost_model_path,
            quantile_path=quantile_path,
            preprocessor_path=preprocessor_path,
        )

        print("[Pipeline] All 5 Pipeline Stages Successfully Loaded and Ready.")

    def run_inspection(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        vehicle_metadata: Optional[Dict[str, Any]] = None,
        viewpoint_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute complete 5-stage inspection workflow.

        Parameters:
        -----------
        image_input : file path, numpy BGR array, or PIL Image.
        vehicle_metadata : Dict with 'year', 'make', 'bodyStyle', 'drivetrain', 'runsDrives'.
        viewpoint_hint : optional str ('front', 'side', 'rear') for component spatial prior.

        Returns:
        --------
        Dict with comprehensive inspection summary, damage items, cost estimate, and annotated image.
        """
        # Default metadata if not provided
        if vehicle_metadata is None:
            vehicle_metadata = {
                "year": 2021,
                "make": "TOYOTA",
                "bodyStyle": "SEDAN",
                "drivetrain": "FWD",
                "runsDrives": "Run & Drive Verified",
            }

        # 1. Load image to BGR numpy
        if isinstance(image_input, (str, Path)):
            img_bgr = cv2.imread(str(image_input))
            if img_bgr is None:
                raise FileNotFoundError(f"Failed to read image at: {image_input}")
            img_path_str = str(image_input)
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
            img_path_str = None
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input.copy()
            img_path_str = None
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input)}")

        orig_h, orig_w = img_bgr.shape[:2]
        total_pixels = float(orig_h * orig_w)

        # 2. Global Severity Assessment (ResNet18)
        if img_path_str and Path(img_path_str).exists():
            global_sev = self.severity_assessor.assess_global_image(img_path_str)
        else:
            # Fallback to in-memory PIL
            pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            temp_path = REPO_ROOT / "evaluation" / "temp_eval.jpg"
            pil_img.save(temp_path)
            global_sev = self.severity_assessor.assess_global_image(temp_path)
            if temp_path.exists():
                temp_path.unlink()

        # 3. Two-Stage Detection & Fine-Grained Classification
        _, raw_detections = self.two_stage_detector.predict(img_bgr)

        # 4. Component Identification & Instance DSI
        processed_damages: List[Dict[str, Any]] = []
        cost_bridge_detections: List[Dict[str, Any]] = []
        overlay_masks: List[Optional[np.ndarray]] = []

        for det in raw_detections:
            # det keys: 'bbox_xyxy', 'detector_class', 'classifier_class', 'classifier_conf', 'mask_area_ratio', '_mask'
            x1, y1, x2, y2 = det["bbox_xyxy"]
            box_area = (x2 - x1) * (y2 - y1)
            mask_ratio = det.get("mask_area_ratio")
            area_source = "segmentation_mask" if mask_ratio is not None else "bbox_fallback"
            raw_area_ratio = mask_ratio if mask_ratio is not None else (box_area / total_pixels)
            norm_area = float(np.clip(raw_area_ratio, 0.001, 1.0))
            overlay_masks.append(det.get("_mask"))

            # Calculate normalized xywh center coordinates
            bw_norm = (x2 - x1) / float(orig_w)
            bh_norm = (y2 - y1) / float(orig_h)
            xc_norm = (x1 + x2) / (2.0 * orig_w)
            yc_norm = (y1 + y2) / (2.0 * orig_h)

            damage_type = det["classifier_class"]
            conf = float(det["classifier_conf"])

            # Identify vehicle component
            comp_info = self.component_identifier.identify_component(
                damage_class=damage_type,
                norm_bbox=(xc_norm, yc_norm, bw_norm, bh_norm),
                detector_conf=conf,
                image=img_bgr,
            )

            comp_name = comp_info["primary_component"]

            # Instance Severity (DSI)
            from src.severity.dsi import compute_instance_dsi
            dsi_res = compute_instance_dsi(
                damage_type=damage_type,
                component=comp_name,
                norm_area=norm_area,
                confidence=conf,
            )

            damage_item = {
                "damage_type": damage_type,
                "confidence": round(conf, 4),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "normalized_area_pct": round(norm_area * 100, 2),
                "area_source": area_source,
                "component": comp_name,
                "component_confidence": round(comp_info["confidence"], 4),
                "copart_sector": comp_info["copart_sector"],
                "labor_parts_multiplier": comp_info["cost_multiplier"],
                "dsi_score": dsi_res["dsi_score"],
                "severity_grade": dsi_res["severity_grade"],
            }
            processed_damages.append(damage_item)

            cost_bridge_detections.append({
                "damage_type": damage_type,
                "component": comp_name,
                "norm_area": norm_area,
                "dsi_score": dsi_res["dsi_score"],
                "severity_grade": dsi_res["severity_grade"],
                "copart_sector": comp_info["copart_sector"],
                "confidence": conf,
            })

        # 5. Actuarial Repair Cost & Uncertainty Estimation
        cost_result = self.cost_estimator.predict(
            image_detections=cost_bridge_detections,
            vehicle_metadata=vehicle_metadata,
        )

        # 6. Generate Annotated Overlay Image
        for dmg, part_cost in zip(processed_damages, cost_result.get("part_wise_costs", [])):
            dmg["repair_action"] = part_cost["repair_action"]
            dmg["catalog_part_name"] = part_cost["catalog_part_name"]
            dmg["oem_part_number"] = part_cost["oem_part_number"]
            dmg["listed_part_price_inr"] = part_cost["listed_part_price_inr"]
            dmg["part_cost_inr"] = part_cost["part_cost_inr"]
            dmg["labour_hours"] = part_cost["labour_hours"]
            dmg["labour_rate_inr_per_hour"] = part_cost["labour_rate_inr_per_hour"]
            dmg["labour_cost_inr"] = part_cost["labour_cost_inr"]
            dmg["paint_material_cost_inr"] = part_cost["paint_material_cost_inr"]
            dmg["tax_inr"] = part_cost["tax_inr"]
            dmg["estimated_total_repair_cost_inr"] = part_cost["estimated_total_repair_cost_inr"]
            dmg["price_source"] = part_cost["price_source"]
            dmg["deduplicated_same_part"] = part_cost["deduplicated_same_part"]

        annotated_img = self._render_annotated_image(
            img_bgr, processed_damages, cost_result, overlay_masks=overlay_masks
        )

        # Compile final inspection report
        stage1_desc = (
            "Stage 1: YOLO26s-seg-P2v2 (1024px) Detection & Instance Mask Segmentation"
            if "yolo26" in self.detector_weights_name.lower()
            else "Stage 1: YOLOv8n Damage Localization"
        )
        stage2_desc = (
            "Stage 2: EfficientNet-B0 Crop Classification"
            if self.use_stage2_classifier
            else "Stage 2: Direct Detector Head (GT EffNet-B0 Retired per E2E F1 Kill-Switch)"
        )
        report = {
            "vehicle_profile": {
                "make": vehicle_metadata.get("make", "TOYOTA"),
                "model": cost_result["vehicle_summary"].get("model") or vehicle_metadata.get("model"),
                "year": vehicle_metadata.get("year", 2021),
                "vehicle_age": cost_result["vehicle_summary"]["age_years"],
                "brand_tier": cost_result["vehicle_summary"]["brand_tier"],
                "body_style": cost_result["vehicle_summary"]["body_style"],
                "operable": cost_result["vehicle_summary"]["operable"],
            },
            "inspection_summary": {
                "total_damage_instances": len(processed_damages),
                "total_damaged_area_pct": cost_result["visual_summary"]["damaged_area_ratio_pct"],
                "global_severity_classifier": global_sev["severity_grade"],
                "max_dsi_score": cost_result["visual_summary"]["dsi_score"],
                "composite_severity": cost_result["visual_summary"]["severity_grade"],
                "primary_damaged_component": cost_result["visual_summary"]["primary_component"],
                "primary_impact_sector": cost_result["visual_summary"]["primary_damage_sector"],
            },
            "repair_cost_estimate": {
                "estimated_cost_usd": cost_result["estimated_cost_usd"],
                "confidence_interval_90_usd": cost_result["confidence_interval_90_usd"],
                "estimated_cost_inr": cost_result.get("estimated_cost_inr"),
                "confidence_interval_90_inr": cost_result.get("confidence_interval_90_inr"),
                "cost_breakdown_inr": cost_result.get("cost_breakdown_inr"),
                "catalog_match_summary": cost_result.get("catalog_match_summary"),
                "primary_cost_driver": cost_result["primary_cost_driver"],
            },
            "detected_damages": processed_damages,
            "pipeline_stages_verified": [
                stage1_desc,
                stage2_desc,
                "Stage 3: 10-Component Ontology & Spatial Geometry",
                "Stage 4: Damage Severity Index (DSI) Formulation",
                "Stage 5: HistGradientBoosting & Quantile Cost Regressors",
            ],
        }

        return {
            "report": report,
            "annotated_image": annotated_img,
        }

    def _render_annotated_image(
        self,
        img: np.ndarray,
        damages: List[Dict[str, Any]],
        cost_res: Dict[str, Any],
        overlay_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> np.ndarray:
        """Render high-resolution visual inspection overlay with instance masks & banner."""
        canvas = img.copy()
        h, w = canvas.shape[:2]

        # Draw damage boxes
        colors = {
            "scratch": (0, 215, 255),       # Gold
            "dent": (255, 120, 0),          # Blue
            "crack": (0, 0, 255),           # Red
            "glass shatter": (255, 0, 255), # Magenta
            "lamp broken": (0, 165, 255),   # Orange
            "tire flat": (128, 0, 128),     # Purple
        }

        if overlay_masks:
            mask_layer = canvas.copy()
            has_any_mask = False
            for d, m_bin in zip(damages, overlay_masks):
                if m_bin is None or m_bin.shape[:2] != (h, w):
                    continue
                color = colors.get(d["damage_type"], (0, 255, 0))
                mask_layer[m_bin > 0] = color
                has_any_mask = True
            if has_any_mask:
                canvas = cv2.addWeighted(mask_layer, 0.35, canvas, 0.65, 0.0)

        for d in damages:
            x1, y1, x2, y2 = d["bbox"]
            color = colors.get(d["damage_type"], (0, 255, 0))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

            # Label text
            label = f"{d['component'].upper()} | {d['damage_type']} (DSI: {d['dsi_score']})"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(canvas, (x1, max(0, y1 - 25)), (x1 + lw + 8, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )

        # Header Watermark Banner
        banner_h = 75
        banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
        # Deep blue slate banner
        banner[:] = (40, 30, 20)

        cost_val = cost_res["estimated_cost_usd"]
        ci_low = cost_res["confidence_interval_90_usd"]["lower_bound"]
        ci_high = cost_res["confidence_interval_90_usd"]["upper_bound"]
        if cost_res.get("estimated_cost_inr") is not None:
            inr_val = cost_res["estimated_cost_inr"]
            inr_ci = cost_res.get("confidence_interval_90_inr", {})
            inr_lo = inr_ci.get("lower_bound", inr_val)
            inr_hi = inr_ci.get("upper_bound", inr_val)
            cost_banner_str = f"EST. COST: INR {inr_val:,.0f} [EST. RANGE: INR {inr_lo:,.0f} - {inr_hi:,.0f}]"
        else:
            cost_banner_str = f"EST. REPAIR COST: ${cost_val:,.2f} [90% PI: ${ci_low:,.0f} - ${ci_high:,.0f}]"

        title_text = "CAR DAMAGE AI INSPECTION & COST ESTIMATE"
        cv2.putText(banner, title_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        stats_text = (
            f"Damages: {len(damages)} | DSI: {cost_res['visual_summary']['dsi_score']} ({cost_res['visual_summary']['severity_grade'].upper()}) | "
            f"{cost_banner_str}"
        )
        cv2.putText(banner, stats_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 230, 255), 2)

        # Stack banner on top of image
        annotated_full = np.vstack([banner, canvas])
        return annotated_full
