# Session 07 — Damage2Cost Capstone Upgrade Plan Execution

**Repository:** `c:/Users/ASUS/OneDrive/Desktop/Antigravity/Capstone Project/car-damage-ai`  
**Plan:** `Damage2Cost_Capstone_Upgrade_Plan.md` (Common Controls + Steps 1–6)  
**Baseline Tag:** `v0.1-capstone-baseline` (`0aa16df`)  

---

## 1. Common Controls (Baseline Governance & Split Integrity)
- Preserved git tag `v0.1-capstone-baseline` at `0aa16df` (`2ac3b47937aeb2c4b5003364677a211207fcfcec`).
- Added SHA-256 baseline artifact register and deduplicated experiment run logging in `src/experiments/run_register.py` alongside `build_split_manifest_from_csv` and `_hash_image_record` in `src/utils/dataset_manifest.py`.
- Generated:
  - `evaluation/phase_b/baseline_register.json` (19 baseline files hashed).
  - `evaluation/phase_b/data3a_duplicate_audit.json`: audited `data3a` (`1,631` total: `1,141` train / `245` val / `245` test), finding `3` exact SHA-256 duplicates and `10` near-pHash (`<= 4`) cross-split pairs (`12` val/test duplicate rows excluded in `data/processed/severity_metadata_dedup_stratified.csv` leaving `1,141 / 239 / 239`).
  - `evaluation/phase_b/run_register.jsonl` recording local RTX 2050 runs cleanly.

---

## 2. Step 1 — Severity Split-Lock, CORAL Decoding Fix & 3-Seed RTX 2050 Reproduction
- Updated `src/severity/train_severity.py` with `resolve_locked_severity_splits`, `--split-csv`, `--split-seed`, `--grad-accum`, checkpoint `seed` / `split_csv_sha256` persistence, and CUDA cache cleanup (`--seed` no longer scrambles train/val/test).
- **Fixed CORAL inference probability decoding (`src/severity/ordinal.py`):** Replaced argmax decoding over class-probability margins with monotone cumulative thresholding `coral_probs_to_class` (`sum(P(y > k) > 0.5)`), resolving `moderate`-class collapse and propagating the fix across `evaluate_severity.py`, `eval_ensemble.py`, and `assessor.py`.
- Created `src/severity/run_severity_benchmark.py` and executed all 3 training seeds (`42, 123, 2026`) locally on RTX 2050 (`evaluation/phase_b_reports/severity_repro_summary.json`):

| Condition (Test Split) | Test N | Acc. (Mean +/- SD) | Bal. Acc. | Macro-F1 | QWK | Ord. MAE | Ext. Err. | Latency |
|---|---|---|---|---|---|---|---|---|
| `CORAL ResNet-18 (224)` | 245 | `71.02% +/- 0.71%` | `70.91% +/- 0.70%` | `0.7033 +/- 0.0135` | `0.7462 +/- 0.0192` | `0.3102 +/- 0.0082` | `2.04% +/- 1.08%` | `1.08 ms` |
| `CORAL ConvNeXt-Small (224)` | 245 | **`73.88% +/- 4.71%`** | **`73.77% +/- 4.76%`** | **`0.7240 +/- 0.0625`** | **`0.7951 +/- 0.0248`** | **`0.2721 +/- 0.0478`** | **`1.09% +/- 0.23%`** | `5.08 ms` |
| `CORAL ConvNeXt-Small (384)` | 245 | `71.29% +/- 2.46%` | `71.13% +/- 2.45%` | `0.6820 +/- 0.0303` | `0.7773 +/- 0.0114` | `0.3034 +/- 0.0225` | `1.63% +/- 0.41%` | `13.48 ms` |
| `CORAL ConvNeXt-Small (384) + TTA` | 245 | `71.97% +/- 0.62%` | `71.80% +/- 0.62%` | `0.6888 +/- 0.0053` | `0.7799 +/- 0.0083` | `0.2980 +/- 0.0070` | `1.77% +/- 0.47%` | `26.72 ms` |
| `Dedup Holdout (384 + TTA)` | 239 | `72.25% +/- 0.48%` | `71.82% +/- 0.51%` | `0.6908 +/- 0.0029` | `0.7812 +/- 0.0071` | `0.2957 +/- 0.0048` | `1.81% +/- 0.48%` | `26.64 ms` |

- Note: Single-seed `ConvNeXt-Small (224)` reached up to `77.55%` Acc (`0.8107` QWK, seed `123`), while TTA (`384px`) cut cross-seed accuracy SD nearly 4x (`2.46% -> 0.62%`), and cross-split duplicate removal slightly improved metrics (`72.25%` Acc / `0.7812` QWK on `N=239`).

---

## 3. Step 2 — CarDD Deficit & Visual Failure Audit + Clean-Car Harness
- Created `src/experiments/audit_cardd_deficits.py` and ran against `evaluation/phase_b_reports/cardd_dent_scratch_audit.json`:
  - `dent`: `0.3674` vs Wang et al. `0.422` Box AP (`-5.46 pp`), `0.3429` vs `0.405` Mask AP (`-6.21 pp`), `<128^2` small recall `0.4324`.
  - `scratch`: `0.358` vs `0.423` Box AP (`-6.50 pp`), `0.2883` vs `0.343` Mask AP (`-5.47 pp`), `<128^2` small recall `0.5147`.
  - Visual failure taxonomy confirmed on `data/Datasets/test/images/*.jpg`:
    1. `002356.jpg`: windshield vertical pole reflection flagged as `glass shatter` (`score=0.9042`, `max_iou_any_gt=0.0`).
    2. `000422.jpg`: unannotated adjacent-car white paint-transfer scrapes detected as `scratch` (`score=0.8804`, `max_iou_any_gt=0.0` — GT omission).
    3. `003011.jpg`: horizontal fender-lip scrape predicted `scratch` (`score=0.8485`, `max_iou_any_gt=0.197`) vs GT `dent` over the crease.
    4. `001799.jpg`: compound door damage (`549.18x535.29`) labeled `scratch` in GT vs `dent` prediction (`IoU=0.807`).
- Added `copy_paste` & `cls_weight` options to `src/detection/train_cloud_detector.py`, added `evaluate_combined_damaged_and_clean` to `src/detection/evaluate_coco_ap.py`, and regenerated `notebooks/phase_b_colab_master.ipynb` and `notebooks/phase_b_kaggle_t4x2.ipynb`.

---

## 4. Steps 3–5 — Protocol Harnesses (Invoices, Dual-Annotator Panels, Recall-Guarded Verifier)
- **Step 3 (`src/cost/evaluate_paired_invoices.py`, `docs/templates/workshop_invoices_template.csv`):** Implemented `P0–P4` `GroupKFold` ladder, vehicle-clustered paired bootstrap CI, Split CQR sample-size rank guard (`ceil((1-alpha)*(n_cal+1)) > n_cal`), EXIF metadata scrubber (`strip_image_exif`), and standardized intake schema.
- **Step 4 (`src/component/panel_segmenter.py`, `scripts/validate_components.py`):** Added `evaluate_panel_methods_and_agreement` (dual-annotator Cohen's kappa + downstream OEM pricing impact) and emitted `evaluation/component/component_human_validation_dual_template.csv`.
- **Step 5 (`src/classification/train_fp_verifier.py`):** Added `per_class_recall`, recall-tolerance kill-switch (`max_recall_drop`, `guarded_classes`), and validation threshold tuning (`tune_verifier_thresholds_on_val`).

---

## 5. Step 6 — Compiled Tables, Manuscript Update & Test Verification
- Recompiled benchmark tables via `python src/experiments/compile_benchmark_tables.py` -> `evaluation/phase_b/compiled_summary.json` and `evaluation/phase_b/compiled_tables.tex` (fixing `$---$` -> `---` for missing mask rows and adding 3-seed severity rows).
- Updated `research/conference_manuscript.tex` (Abstract, Stage 4 CORAL methodology & results table, Stage 1-2 CarDD failure forensics, dataset audit, and Route A/B readiness boundaries). Note: `pdflatex` / `latexmk` binaries are not installed on this local Windows machine, so Overleaf PDF compilation was not executed locally.
- Verified full repository test suite after all code and manuscript edits: `pytest tests -v` -> **`79 passed, 10 warnings in 109.44s`**.
