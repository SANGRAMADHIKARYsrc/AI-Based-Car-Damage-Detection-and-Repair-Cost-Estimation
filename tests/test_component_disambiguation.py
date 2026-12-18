"""TDD tests for red-paint robustness in front vs rear bumper disambiguation."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.component.identifier import VehicleComponentIdentifier


def test_uniform_red_car_front_bumper_does_not_force_rear_bumper():
    """A uniformly red-painted car front should not trigger rear taillight false alarm."""
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    # Uniform crimson body paint across upper & lower vehicle (BGR format)
    img[:, :] = (25, 25, 210)
    # Bright white headlights on left & right upper fascia
    img[70:105, 25:75] = (245, 245, 245)
    img[70:105, 225:275] = (245, 245, 245)

    identifier = VehicleComponentIdentifier()
    res = identifier.identify_component(
        damage_class="dent",
        norm_bbox=(0.50, 0.80, 0.35, 0.16),
        detector_conf=0.90,
        image=img,
    )
    assert res["primary_component"] == "front_bumper"


def test_localized_bilateral_taillights_on_silver_car_resolves_rear_bumper():
    """Localized left/right red taillight clusters on neutral paint should resolve rear_bumper."""
    img = np.full((200, 300, 3), 170, dtype=np.uint8)  # Silver/gray car body
    # Symmetric red taillight clusters in upper-lateral fascia (BGR)
    img[75:105, 25:65] = (15, 15, 225)
    img[75:105, 235:275] = (15, 15, 225)

    identifier = VehicleComponentIdentifier()
    res = identifier.identify_component(
        damage_class="dent",
        norm_bbox=(0.50, 0.80, 0.35, 0.16),
        detector_conf=0.90,
        image=img,
    )
    assert res["primary_component"] == "rear_bumper"
