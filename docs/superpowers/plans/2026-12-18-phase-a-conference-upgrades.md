# Phase A Conference Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute all conference-paper upgrades immediately runnable on local disk—freezing the baseline, adding CatBoost + Split Conformalized Quantile Regression (CQR), training/evaluating CORAL ordinal severity + zero-detection abstention on `data3a`, replacing hardcoded diagnostic numbers in `error_analysis.py` with measured statistics, improving red-car component disambiguation, and reconciling `journal_manuscript.tex`.

**Architecture:** Preserve all existing Base Paper checkpoints (`phase4_yolov8n_baseline`, `phase5_damage_classifier`, `phase7_severity_model`, `best_cost_model.joblib`, `quantile_models.joblib`) untouched so exact baseline-vs-upgraded comparisons remain reproducible. Add new modular extensions (`src/cost/conformal.py`, `src/severity/ordinal.py`, updated `src/component/identifier.py`, updated `src/experiments/error_analysis.py`) behind strict unit/integration tests before running experiments and updating the manuscript.

**Tech Stack:** Python 3.10, PyTorch 2.4 (`cuda` / RTX 2050 4 GB), Scikit-Learn, LightGBM, XGBoost, CatBoost, SHAP, OpenCV, Pytest.

**Spec:** [conference_upgrade_blueprint.md](file:///C:/Users/ASUS/.gemini/antigravity/brain/b8c15c19-3f87-49ce-947f-b7e5c43f2a52/conference_upgrade_blueprint.md)

## Global Constraints

- Preserve existing Base Paper model checkpoints and baseline JSON outputs; write upgraded outputs alongside or into clearly versioned artifacts (`phase9_cqr_evaluation.json`, `phase7_ordinal_severity_report.json`, etc.).
- Strict anti-leakage: CQR calibration uses `cost_X_val.npy` / `cost_y_val_raw.npy` strictly (never `cost_X_test.npy`), and test evaluation runs once on untouched `cost_X_test.npy`.
- Maintain 100% backward compatibility with existing tests (`tests/test_part_catalog_cost.py`, `tests/test_phase8_cost_dataset.py`, `tests/test_phase9_cost_model.py`, `tests/test_phase13_pipeline.py`).
- Every reported metric in `research/journal_manuscript.tex` must trace directly to generated JSON/CSV artifacts from this session—zero hardcoded or extrapolated figures.

## Review Focus

- **Log-space vs. dollar-space CQR inversion:** Ensure conformal intervals remain non-negative (`lower >= 0`), monotonic (`lower <= median <= upper`), and handle quantile crossing without collapsing interval width.
- **Zero-detection abstention in severity:** When YOLO emits 0 detections, `assess_vehicle_damage` must not silently emit a misleading `"minor"` confidence claim without flagging abstention/unknown while preserving valid existing schema keys.
- **Uniform red paint on front-view cars:** Taillight disambiguation must distinguish localized upper-lateral red taillight pairs from uniform red car body paint.
- **Subprocess/test working directory & memory:** Keep batch sizes compatible with 4 GB VRAM (`RTX 2050`) and test scripts from repo root.
- **No accidental manuscript overclaiming:** Keep Option B scope explicit in `journal_manuscript.tex` (no fake visual-cost claims on Copart).

---

### Task 1: Baseline Snapshot & Dependency Lock

**Files:**
- Create: `evaluation/baseline_manifest.json`
- Test: `pytest tests -q`

- [ ] **Step 1:** Verify `catboost` and `shap` installation completes cleanly.
- [ ] **Step 2:** Record baseline snapshot (git HEAD, installed package versions, checksums/metrics of existing checkpoints, and `requirements_lock.txt` or manifest JSON) into `evaluation/baseline_manifest.json`.
- [ ] **Step 3:** Confirm existing 17 pytest tests pass.

---

### Task 2: Split Conformalized Quantile Regression (CQR), Feature Consistency Fix & CatBoost Benchmark

**Files:**
- Create: `src/cost/conformal.py`
- Modify: `src/cost/train_cost_models.py`
- Modify: `src/cost/evaluate_cost_model.py`
- Modify: `src/cost/cost_estimator.py`
- Test: `tests/test_conformal_cqr.py`

**Interfaces:**
- Produces in `src/cost/conformal.py`:
  - `fit_cqr_calibrator(q_low, q_high, y_cal, alpha=0.10, space="log") -> dict`
  - `apply_cqr_intervals(q_low, q_high, calibrator, point_pred=None, abstain_rel_width=2.0) -> dict`
  - `compute_interval_metrics(y_true, lower, upper, alpha=0.10) -> dict` (PICP, MPIW, median width, Winkler/interval score)

- [ ] **Step 1: Write failing TDD tests** in `tests/test_conformal_cqr.py` testing:
  - Finite-sample conformal quantile calculation on synthetic residuals achieves `>= 1 - alpha` empirical coverage.
  - Quantile crossing (`q_low > q_high`) is resolved consistently (`min/max` sorting before conformity scoring).
  - Non-negativity (`lower >= 0`) and abstention flagging when `interval_width / max(point_pred, 1.0) > abstain_rel_width`.
- [ ] **Step 2: Run failing tests** (`pytest tests/test_conformal_cqr.py -v`).
- [ ] **Step 3: Implement `src/cost/conformal.py`**, fix feature-group partitioning in `src/cost/train_cost_models.py` (distinguishing `19` pure metadata vs `47` metadata+triage vs `57` full multimodal), benchmark `CatBoostRegressor` on `val`/`test`, calibrate Split CQR on `cost_X_val`, evaluate on `cost_X_test`, compute subgroup coverage (by cost tier & brand tier) and SHAP importances, and wire optional CQR calibration loading into `RepairCostEstimator`.
- [ ] **Step 4: Run tests & benchmark scripts**, verifying all tests pass and saving `evaluation/cost/phase9_cqr_evaluation.json`.

---

### Task 3: CORAL Ordinal Severity Model, Learned Thresholds & Quality/Abstention Gate

**Files:**
- Create: `src/severity/ordinal.py`
- Modify: `src/severity/assessor.py`
- Modify: `src/severity/train_severity.py` (or keep separate `--loss ordinal` flag preserving baseline)
- Modify: `src/severity/evaluate_severity.py`
- Test: `tests/test_ordinal_severity.py`

**Interfaces:**
- Produces in `src/severity/ordinal.py`:
  - `CoralSeverityClassifier(backbone_name="resnet18", num_classes=3, pretrained=True, dropout_rate=0.3, hidden_dim=128)`
  - `coral_loss(logits, targets) -> torch.Tensor`
  - `coral_logits_to_probs(logits) -> torch.Tensor`
  - `compute_ordinal_metrics(y_true, y_pred) -> dict` (accuracy, macro_f1, balanced_accuracy, qwk, ordinal_mae, extreme_error_rate)
- Produces in `src/severity/assessor.py`:
  - `assess_image_quality(image_input) -> dict` (Laplacian blur variance, brightness, quality_ok)
  - `assess_vehicle_damage(..., abstain_on_zero_detections=True)` flagging `abstain_for_review` / `severity_status="abstain_no_detections"` when `len(detections) == 0`.

- [ ] **Step 1: Write failing TDD tests** in `tests/test_ordinal_severity.py` verifying:
  - CORAL probability monotonicity (`P(y > 0) >= P(y > 1)` in expectation / valid probability simplex summing to `1.0`).
  - `compute_ordinal_metrics` correctly penalizes `minor <-> severe` (`extreme_error_rate`) and computes QWK.
  - `assess_image_quality` flags ultra-blurry or black images; `assess_vehicle_damage([])` triggers abstention rather than silent `"minor"` certainty.
- [ ] **Step 2: Run failing tests** (`pytest tests/test_ordinal_severity.py -v`).
- [ ] **Step 3: Implement `src/severity/ordinal.py` and update `src/severity/assessor.py`**, then train/evaluate ordinal ResNet-18 (to `models/severity/phase7_ordinal_model/best_ordinal_model.pt`) on the exact `severity_metadata_stratified.csv` split (`1,141 / 245 / 245`) and compare directly against baseline `phase7_severity_model` (`62.04%` acc) on `test`.
- [ ] **Step 4: Run full severity tests and verify evaluation JSONs (`evaluation/severity/phase7_ordinal_report_test.json`).**

---

### Task 4: Fix Hardcoded Diagnostics, Red-Car Component Logic & Cross-Domain Denominators

**Files:**
- Modify: `src/component/identifier.py`
- Modify: `src/experiments/error_analysis.py`
- Modify: `src/experiments/generalization_eval.py`
- Test: `tests/test_component_disambiguation.py`

- [ ] **Step 1: Write failing TDD tests** in `tests/test_component_disambiguation.py` testing:
  - Uniform red body paint on upper frame does NOT blindly override `front_bumper` when red is uniformly spread across center/upper hood vs localized bilateral taillight regions.
  - True rear-bumper image with localized bilateral taillight clusters resolves to `rear_bumper`.
- [ ] **Step 2: Run failing tests** (`pytest tests/test_component_disambiguation.py -v`).
- [ ] **Step 3: Implement localized bilateral taillight vs uniform body-paint check in `src/component/identifier.py`** and re-run `scripts/validate_components.py --evaluate` on the 150 annotated CarDD test boxes to verify accuracy/F1 (keep only if it preserves or improves accuracy).
- [ ] **Step 4: Replace hardcoded strings in `src/experiments/error_analysis.py`** with live computed diagnostics on CarDD test (`N=374` images, small `<32^2` px box recall, class-pair swaps), `data3a` test (`N=245`), and Copart test (`N=2,878`), and align `src/experiments/generalization_eval.py` baseline F1 (`0.6961`) and COCO AP evaluator hooks.

---

### Task 5: Update Manuscript (`research/journal_manuscript.tex`) with Verified Phase A Results & Conference Formatting

**Files:**
- Modify: `research/journal_manuscript.tex` (or verify compilation if `pdflatex` is available)

- [ ] **Step 1:** Reconcile all audited discrepancies (`50` -> `100` YOLO epochs, remove false Eq. 1 active-loss claim, clarify GT vs predicted crop scope, reconcile `45/47` feature counts and `245/248` `data3a` splits, fix `"clinical deployment"` -> `"operational deployment"`, reconcile `0.531` vs `0.6961` VeHIDE denominator).
- [ ] **Step 2:** Integrate newly verified Phase A results (`CatBoost`, Split CQR `PICP`/`MPIW`/subgroup coverage, CORAL ordinal severity + QWK + abstention, live-computed error taxonomy) strictly matching saved JSON outputs.
- [ ] **Step 3:** Run full `pytest tests -q` and final verification audit.
