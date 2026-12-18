# Project Session Log: 04chat — Conference Upgrade Roadmap, Phase A Implementation & IEEE Conference Manuscript

**Project:** AI-Based Car Damage Detection and Repair Cost Estimation (`Damage2Cost`)  
**Date:** 2026-12-18  
**Status:** Phase A technical upgrades complete (`27 passed` pytest), empirical evaluations verified, and Overleaf-ready IEEE conference manuscript drafted (`research/conference_manuscript.tex`)

---

## 1. Feasibility Audit & Conference Upgrade Strategy

1. **Roadmap Feasibility Assessment (`Damage2Cost_Conference_Upgrade_Roadmap.md`)**:
   - Audited workspace datasets, model checkpoints, hardware (`NVIDIA GeForce RTX 2050`, 4 GB VRAM), and Python environment (`Python 3.10.11`, `PyTorch 2.4.1+cu124`).
   - Identified missing raw vision image folders (`data/Datasets/train/`, `data/Datasets/val/`, `data/Datasets/image/`, `data/Datasets/validation/`, `data/processed/damage_crops/`) omitted per `.gitignore`, while confirming CarDD `test/` (`374` images/labels), `data3a` (`1,631` images; `1,141 / 245 / 245` stratified splits), Copart tabular splits (`13,424 / 2,876 / 2,878`), and CarDekho INR catalog (`2,525` rows) are present locally.
   - Separated immediately runnable **Phase A** upgrades (on-disk pricing, CQR, ordinal severity, error audits, component guard, manuscript reconciliation) from **Phase B/C** upgrades requiring restored CarDD/VehiDE images or workshop paired invoices.

2. **Senior Researcher Blueprint & Commercial Roadmap**:
   - Prepared comprehensive blueprint artifact (`conference_upgrade_blueprint.md` in conversation artifacts) and local execution plan (`docs/superpowers/plans/2026-12-18-phase-a-conference-upgrades.md`).
   - Defined future post-conference tracks:
     - **Consumer Quick-Estimate App:** Guided 2-photo capture (wide context + close-up) + vehicle metadata for fast minor scratch/dent repair ranges with visible-exterior-only disclaimers.
     - **B2B Insurance Claims API:** 360° multi-view deduplication, VIN trim lookup, EXIF/duplicate anti-fraud screening, PII plate/face redaction, and CQR uncertainty-gated human adjuster triage.

---

## 2. Accomplishments This Session (Phase A — Verified Implementation)

1. **Baseline Preservation & Environment Lock**:
   - Installed `catboost==1.2.10` and `shap==0.49.1`.
   - Saved baseline artifact & environment manifest at `evaluation/baseline_manifest.json` (`git HEAD: ebda8abaf1a258b525393c2ed8bc704b24296bf3`) without overwriting any Base Paper weights.

2. **Stage 5 Actuarial Upgrade: CatBoost, Multi-Seed Stability, Split CQR & SHAP**:
   - Created `src/cost/conformal.py` implementing Split Conformalized Quantile Regression (log-space & dollar-space conformity scoring, quantile-crossing sorting, Winkler interval score, subgroup PICP breakdown, and wide-interval abstention flagging).
   - Fixed the `45` vs `47` feature subset mismatch in `src/cost/train_cost_models.py` (`visual_kw = ["visual_"]`).
   - Ran `src/cost/run_cqr_and_catboost_upgrade.py` across frozen Copart splits (`13,424` train / `2,876` val calibration / `2,878` test), saving `models/cost/cqr_calibrator.joblib`, `evaluation/cost/phase9_cqr_evaluation.json`, and `evaluation/cost/phase9_shap_importance.png`:
     - **`CatBoost` Test Performance:** `MAE = $4,664.36`, `MedAE = $3,001.53`, `RMSE = $7,509.39`, `R² = 0.4598`, `WAPE = 34.32%` (vs `HistGBR` `MAE = $4,701.78`, `R² = 0.4528`).
     - **3-Seed Stability (`42, 123, 2026`):** `CatBoost $4,663.74 ± $1.31` vs `HistGBR $4,707.16 ± $10.34` (paired bootstrap 95% CI of `HistGBR - CatBoost`: `[+$3.47, +$71.75]`).
     - **Split CQR Calibration (Log Space, `q_hat = 0.0803`):** Test empirical coverage raised from **`86.62%` → `90.17%`** (nominal `90%`), Winkler score improved from `$28,626.27` → **`$28,411.93`**, `10.18%` wide-interval abstention rate.
     - **Subgroup Audit:** Standard (`90.38%`) and premium (`91.82%`) vehicles satisfy nominal `90%`; luxury (`87.37%`) and severe losses `>= $30k` (`57.98%` raw → `69.68%` CQR) highlight non-marginal risk requiring human review flags.
     - **SHAP Top Drivers (`N=1,000`):** `vehicle_age` (`0.2832`), `drivetrain_clean_FWD` (`0.0818`), `vehicle_age_sq` (`0.0613`), `is_operable` (`0.0587`).
   - Wired optional `cqr_calibrator.joblib` loading cleanly into `src/cost/cost_estimator.py`.

3. **Stage 4 Upgrade: CORAL Ordinal Severity Learning & Safe Abstention (`data3a`)**:
   - Created `src/severity/ordinal.py` implementing `CoralSeverityClassifier`, `coral_loss`, monotonic cumulative probability projection, and ordinal metrics (`qwk`, `balanced_accuracy`, `ordinal_mae`, `extreme_error_rate`).
   - Added `assess_image_quality` (Laplacian blur + exposure checks) and `abstain_on_zero_detections` (`unknown` / `abstain_no_detections`) in `src/severity/assessor.py`.
   - Updated `src/severity/train_severity.py` and `src/severity/evaluate_severity.py` with `--loss coral` and `--out-prefix`.
   - Trained CORAL ResNet-18 to `models/severity/phase7_ordinal_model/best_ordinal_model.pt` (`25` epochs, best val QWK `0.7405`) and compared against preserved baseline CE ResNet-18 on `data3a` test (`N = 245`):
     - **Baseline CE (`phase7_baseline_ce_severity_report_test.json`):** `62.04%` Acc, `0.6259` Macro-F1, `0.5951` QWK, `0.4163` Ordinal MAE, `3.67%` extreme error rate (`3.47 ms`/img).
     - **CORAL Ordinal (`phase7_ordinal_coral_severity_report_test.json`):** **`70.61%` Acc** (`+8.57 pp`), **`0.7045` Macro-F1**, **`0.7354` QWK** (`+0.1403`), **`0.3143` Ordinal MAE**, **`2.04%` extreme error rate** (`-44.4%` relative reduction) at `3.50 ms`/img.

4. **Stage 2 Predicted-Crop Audit & Padding Sweep (`CarDD test`, $N=374$)**:
   - Created `src/classification/evaluate_predicted_crops.py` and saved `evaluation/classification/phase5_predicted_crop_eval_test.json`.
   - On `524` matched boxes (out of `785` GT / `903` predicted boxes at `conf=0.25`, `IoU >= 0.50`), `10%` padding achieved `95.23%` matched-crop accuracy (`0.5948` E2E F1) vs `15%` `94.85%` (`0.5900` E2E F1), while YOLO-only scored `95.80%` matched accuracy (`0.6007` E2E F1) — documenting why Stage 2 needs background-FP class training on predicted boxes.

5. **Stage 3 Red-Car Disambiguation Guard & Empirical Error/Transfer Fixes**:
   - Updated `src/component/identifier.py` with `is_uniform_red_body` (`upper_pct > 45.0` and `center_pct > 40.0`), passing red-car unit tests while maintaining `87.33%` accuracy (`0.8477` macro-F1) across the `150` annotated CarDD boxes.
   - Rewrote `src/experiments/error_analysis.py` to replace all hardcoded failure percentages with live computed metrics (`evaluation/error_analysis/phase12_error_taxonomy.json`: CarDD `<32²` px recall `14.29%` (`1/7`), `32²–96²` recall `25.00%` (`21/84`), `≥96²` recall `69.88%` (`485/694`), `AR>4` recall `29.51%` (`18/61`); Copart `>50%` relative error `24.64%`).
   - Updated `src/experiments/generalization_eval.py` to read actual Phase 4 baseline F1 (`0.6961`) instead of hardcoded `0.531`.

6. **Conference Manuscript Created (`research/conference_manuscript.tex`)**:
   - Authored Overleaf-compatible `\documentclass[conference]{IEEEtran}` manuscript (`~3,822` prose/table words) with native B&W TikZ/PGFPlots, Base-vs-Upgraded comparison table, reconciled discrepancies (`100` YOLO epochs, unweighted loss clarification, `45/47`, `245/248`, `"operational deployment"`), and verified citations (CORAL, CQR, CatBoost, SHAP).
   - Preserved `research/journal_manuscript.tex` intact as the archived base manuscript.

---

## 3. Verification & Test Suite Status

- Added unit test suites:
  - `tests/test_conformal_cqr.py` (4 tests)
  - `tests/test_ordinal_severity.py` (4 tests)
  - `tests/test_component_disambiguation.py` (2 tests)
- Ran full suite after final code edits:
  ```powershell
  pytest tests -q
  # Result: 27 passed, 10 warnings in 9.23s
  ```

---

## 4. Agenda for Next Session (Phase B/C)

1. Restore `data/Datasets/train/`, `data/Datasets/val/` (CarDD), and `data/Datasets/validation/` (VehiDE) images into the workspace.
2. Install `sahi` and `albumentations`, then benchmark `YOLOv8s` / `YOLO11s-seg` + P2 head + SAHI + glare/negative augmentation (via cloud GPU if `1024px` exceeds 4 GB RTX 2050 VRAM).
3. Retrain Stage 2 on predicted/jittered boxes with a `background` false-positive rejection class.
4. Run full `2,324`-image VeHIDE COCO AP evaluation (`AP50` / `AP50-95`) and optional paired workshop photo+invoice collection for residual hybrid pricing.
5. Compile `research/conference_manuscript.tex` on Overleaf and run final co-author review for the target conference deadline.
