"""TDD tests for validation-tuned CORAL probability ensemble & TTA evaluation."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.severity.eval_ensemble import combine_weighted_probs, tune_ensemble_weights_on_val


def test_tune_ensemble_weights_strictly_selects_better_model_on_val():
    y_val = np.array([0, 1, 2, 0, 1, 2, 1, 2])
    # Model A is accurate; Model B is noisy
    p_a = np.array([
        [0.85, 0.10, 0.05],
        [0.10, 0.80, 0.10],
        [0.05, 0.10, 0.85],
        [0.80, 0.15, 0.05],
        [0.15, 0.75, 0.10],
        [0.05, 0.15, 0.80],
        [0.15, 0.75, 0.10],
        [0.05, 0.15, 0.80],
    ])
    p_b = np.full_like(p_a, 1.0 / 3.0)

    weights, val_metrics = tune_ensemble_weights_on_val([p_a, p_b], y_val, step=0.25)
    assert len(weights) == 2
    assert abs(sum(weights) - 1.0) < 1e-6
    assert weights[0] >= 0.75
    assert val_metrics["accuracy"] == 1.0
    assert val_metrics["qwk"] == 1.0

    blended = combine_weighted_probs([p_a, p_b], weights)
    assert blended.shape == p_a.shape
    assert np.allclose(blended.sum(axis=-1), 1.0, atol=1e-5)


def test_eval_ensemble_cli_runs_without_pythonpath():
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src" / "severity" / "eval_ensemble.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "--weights" in proc.stdout
