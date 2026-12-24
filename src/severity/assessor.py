"""Phase 7 — Vehicle Severity Assessor Engine.

Fuses:
1. Deep visual global severity classification (minor, moderate, severe)
2. Localized instance-level Damage Severity Index (DSI)
Provides holistic damage severity assessment for repair cost estimation.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import cv2
import numpy as np
from PIL import Image
import torch

from .dataset import SEVERITY_CLASSES, get_severity_transforms
from .dsi import compute_instance_dsi
from .model import DamageSeverityClassifier
from .ordinal import CoralSeverityClassifier, coral_probs_to_class


def assess_image_quality(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    min_blur_var: float = 40.0,
    min_brightness: float = 25.0,
    max_brightness: float = 235.0,
) -> Dict[str, Any]:
    """Check focus sharpness (Laplacian variance) and exposure before severity inference."""
    if isinstance(image_input, (str, Path)):
        img_bgr = cv2.imread(str(image_input))
        if img_bgr is None:
            return {
                "quality_ok": False,
                "blur_variance": 0.0,
                "mean_brightness": 0.0,
                "reasons": ["unreadable_image"],
            }
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    elif isinstance(image_input, Image.Image):
        gray = cv2.cvtColor(np.array(image_input.convert("RGB")), cv2.COLOR_RGB2GRAY)
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            gray = image_input
        else:
            gray = cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY)
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    reasons: List[str] = []
    if blur_var < min_blur_var:
        reasons.append("low_sharpness_blur")
    if mean_brightness < min_brightness:
        reasons.append("underexposed_dark")
    elif mean_brightness > max_brightness:
        reasons.append("overexposed_bright")

    return {
        "quality_ok": len(reasons) == 0,
        "blur_variance": round(blur_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "reasons": reasons,
    }


class VehicleSeverityAssessor:
    """Holistic vehicle damage severity assessor."""

    def __init__(
        self,
        model_weights: Optional[Union[str, Path]] = None,
        device: str = "cuda",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.model = None
        self.transform = get_severity_transforms(img_size=224, is_train=False)

        if model_weights and Path(model_weights).exists():
            ckpt = torch.load(model_weights, map_location=self.device, weights_only=False)
            backbone = ckpt.get("config", {}).get("model", {}).get("backbone", "resnet18")
            loss_type = ckpt.get("loss_type", "ce")
            self.loss_type = loss_type
            if loss_type == "coral":
                self.model = CoralSeverityClassifier(
                    backbone_name=backbone, num_classes=3, pretrained=False
                ).to(self.device)
            else:
                self.model = DamageSeverityClassifier(
                    backbone_name=backbone, num_classes=3, pretrained=False
                ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
        else:
            self.loss_type = "ce"

    def assess_global_image(self, image_path: Union[str, Path]) -> Dict[str, Union[str, float, List[float]]]:
        """Classify global damage severity of a full vehicle image."""
        if self.model is None:
            return {"grade": "moderate", "confidence": 0.5, "probabilities": [0.33, 0.33, 0.34]}

        img = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probs = self.model.predict_proba(tensor)[0].float().cpu().numpy()

        best_idx = int(coral_probs_to_class(probs[None, :])[0]) if self.loss_type == "coral" else int(np.argmax(probs))
        grade = SEVERITY_CLASSES[best_idx]
        confidence = float(probs[best_idx])

        return {
            "severity_grade": grade,
            "confidence": round(confidence, 4),
            "probabilities": {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(SEVERITY_CLASSES)},
        }

    def assess_vehicle_damage(
        self,
        detections: List[dict],
        image_path: Optional[Union[str, Path]] = None,
        abstain_on_zero_detections: bool = True,
    ) -> Dict[str, Any]:
        """Assess overall vehicle severity from both detections and image."""
        quality_res = (
            assess_image_quality(image_path)
            if image_path and Path(image_path).exists()
            else None
        )

        # Global visual assessment if image provided
        global_res = None
        if image_path and Path(image_path).exists() and self.model is not None:
            global_res = self.assess_global_image(image_path)

        if len(detections) == 0 and abstain_on_zero_detections:
            return {
                "overall_severity_grade": "unknown",
                "severity_status": "abstain_no_detections",
                "abstain_for_review": True,
                "max_instance_dsi": 0.0,
                "mean_instance_dsi": 0.0,
                "total_damages": 0,
                "global_assessment": global_res,
                "image_quality": quality_res,
                "instances": [],
            }

        instance_assessments = []
        dsi_scores = []

        for d in detections:
            dmg_type = d.get("damage_type") or d.get("damage_class", "scratch")
            comp = d.get("component", "door")
            norm_area = d.get("norm_area", 0.05)
            conf = d.get("damage_conf") or d.get("confidence", 1.0)

            inst_res = compute_instance_dsi(
                damage_type=dmg_type,
                component=comp,
                norm_area=norm_area,
                confidence=conf,
            )
            instance_assessments.append({**d, **inst_res})
            dsi_scores.append(inst_res["dsi_score"])

        max_dsi = max(dsi_scores) if dsi_scores else 0.0
        avg_dsi = float(np.mean(dsi_scores)) if dsi_scores else 0.0

        # Determine composite severity grade
        if global_res:
            g_grade = global_res["severity_grade"]
            if max_dsi >= 75.0 or g_grade == "severe":
                overall_grade = "severe"
            elif max_dsi >= 40.0 or g_grade == "moderate":
                overall_grade = "moderate"
            else:
                overall_grade = "minor"
        else:
            if max_dsi >= 72.0:
                overall_grade = "severe"
            elif max_dsi >= 38.0:
                overall_grade = "moderate"
            else:
                overall_grade = "minor"

        abstain_flag = bool(quality_res is not None and not quality_res["quality_ok"])
        return {
            "overall_severity_grade": overall_grade,
            "severity_status": "abstain_low_quality" if abstain_flag else "assessed",
            "abstain_for_review": abstain_flag,
            "max_instance_dsi": round(max_dsi, 1),
            "mean_instance_dsi": round(avg_dsi, 1),
            "total_damages": len(detections),
            "global_assessment": global_res,
            "image_quality": quality_res,
            "instances": instance_assessments,
        }
