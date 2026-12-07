# AI-Based Car Damage Detection and Repair Cost Estimation

**B.Tech CSE (AI/ML) Capstone Research Project** — An explainable, end-to-end **5-Stage Vision-Actuarial Pipeline** and interactive web application that detects external vehicle damage from photographs, classifies fine-grained damage types, identifies affected body panels, quantifies structural severity via a **Damage Severity Index (DSI)**, and estimates repair costs in both **INR (₹, India CarDekho OEM/OES spare-parts catalog)** and **USD ($, Copart actuarial regressor with 90% prediction intervals)**.

---

## Table of Contents

- [1. Research Question & Core Hypothesis](#1-research-question--core-hypothesis)
- [2. Recent Updates & Project Evolution](#2-recent-updates--project-evolution)
- [3. System Architecture & 5-Stage Pipeline](#3-system-architecture--5-stage-pipeline)
- [4. Verified Benchmarks & Empirical Results](#4-verified-benchmarks--empirical-results)
- [5. Complete Repository & File Structure](#5-complete-repository--file-structure)
  - [5.1 High-Level Directory Tree](#51-high-level-directory-tree)
  - [5.2 Detailed File-by-File Guide](#52-detailed-file-by-file-guide)
- [6. Technology Stack](#6-technology-stack)
- [7. Quickstart, Launcher & Testing](#7-quickstart-launcher--testing)
- [8. REST API Reference](#8-rest-api-reference)
- [9. Datasets, Licensing & Limitations](#9-datasets-licensing--limitations)
- [10. Development Phases & Roadmap](#10-development-phases--roadmap)

---

## 1. Research Question & Core Hypothesis

> **Research Question:** *Can structured damage information extracted from vehicle images (component + damage type + severity + vehicle features) produce useful repair-cost estimates compared with directly predicting cost from an image?*

Direct black-box image-to-cost regression fails in automotive claims because visually similar damage has radically different repair costs depending on vehicle make/brand tier, model year, panel replaceability (bolt-on fender vs. welded quarter panel), and vehicle operability—and offers zero itemized auditability. This project decomposes inspection into five transparent, verifiable stages that output annotated bounding boxes, component tags, DSI scores, part-wise INR repair actions, and USD quantile prediction bounds.

---

## 2. Recent Updates & Project Evolution

| Update | Commit / Scope | Key Changes Implemented |
|---|---|---|
| **India CarDekho INR Catalog Pricing & UI Integration** | `f22ec8f` | • Added `src/cost/part_catalog_estimator.py` (`PartCatalogCostEstimator`) backed by `data/processed/cardekho_part_prices_inr.csv` (**2,525** rows across **22** makes).<br>• Implemented hierarchical price lookup (`exact_make_model` → `make_median` → `tier_median` → `global_tier_scaled` → `ontology_scaled` → `static_fallback`), filtering `( With Paint )` scraper artifacts.<br>• Added physics/DSI-based repair action selection (`repaint_polish`, `repair_and_repaint`, `replace`), single-piece deduplication (`front_bumper`, `rear_bumper`, `hood`, `roof`), body-style shop multipliers, labour + paint + 18% GST calculation, and catalog-calibrated INR ranges.<br>• Added `GET /api/catalog/vehicles` in `app/backend/main.py`, Make/Model selectors and live `₹ INR` / `$ USD` toggle in `app/frontend/`, updated `src/pipeline/damage_pipeline.py` & `report_generator.py`, and added 7 tests in `tests/test_part_catalog_cost.py`. |
| **Unified Windows Launcher & Data Cleaning Suite** | `149af29` | • Consolidated startup scripts into a single `run.bat` CLI/menu launcher (`start`/`server`, `menu`, `check`/`diag`, `test`, `install`, `clean`, `help`) with `.venv`/`venv` detection, dependency verification, and port cleanup.<br>• Optimized `/api/health` in `app/backend/main.py` with lazy pipeline initialization.<br>• Added modular cleaning pipelines in `src/utils/Data Cleaning/` (`cardd_cleaner.py`, `vehide_cleaner.py`, `severity_cleaner.py`, `copart_cost_cleaner.py`, `run_all_cleaning.py`, `data_cleaning.md`) producing `data/processed/data_cleaning_run_summary.json`. |
| **Rear Bumper Fix, Triage Ablation & Research Audit** | `8d02304` | • Resolved `front_bumper` vs. `rear_bumper` spatial overlap by balancing priors (`0.18` each) in `src/component/spatial_geometry.py` and adding upper-fascia HSV red taillight detection in `src/component/identifier.py`, raising 150-sample component accuracy to **87.33%** (Macro F1 **0.8477**; `rear_bumper` F1 **0.571** from `0.000`).<br>• Added 150-instance manual validation suite (`scripts/validate_components.py`, `evaluation/component/component_human_validation_150.csv`), DSI evaluation on `data3a` (`scripts/evaluate_dsi_on_data3a.py`), and Copart adjuster-triage ablation (`scripts/run_triage_ablation.py`).<br>• Published exhaustive empirical audit (`research/research_paper_evidence_and_verification.md`) and viva Q&A guide (`teacher_questions.md`). |
| **Architecture Specs & Dark v2 Web Application** | `5b4cd46`, `1be0c9c` | • Authored `PROJECT_ARCHITECTURE_AND_DATA_FLOW.md` and `MODEL_TRAINING_PARAMETERS_AND_THRESHOLDS.md`.<br>• Redesigned frontend (`app/frontend/`) to a 3-column Dark Automotive-Tech layout (`25% / 50% / 25%`) with branding (`LOGO.png`), 4 views (`Inspect`, `Reports`, `Methodology`, `About`), 4 demo presets, annotated/original toggle, `localStorage` report history, and JSON/image/print export, plus `submission_guide.md`. |

---

## 3. System Architecture & 5-Stage Pipeline

```
Vehicle Photograph + Metadata (Year, Make, Model, Body Style, Drivetrain, Operability)
        │
        ├──► Stage 1: YOLOv8n Localizer (src/detection/)
        │       └─ Bounding boxes [x1, y1, x2, y2] (conf >= 0.25, NMS IoU = 0.45)
        │
        ├──► Stage 2: EfficientNet-B0 Crop Classifier (src/classification/)
        │       └─ 15% padded ROIs → 6 classes: dent, scratch, crack,
        │          glass shatter, lamp broken, tire flat
        │
        ├──► Stage 3: Component Ontology & Spatial Reasoning (src/component/)
        │       └─ Deterministic rules + 2D spatial Gaussian priors + damage affinity
        │          + HSV taillight disambiguation → 10 panels + Copart loss sector
        │
        ├──► Stage 4: Severity Assessment (src/severity/)
        │       ├─ Instance-level Damage Severity Index: DSI in [0, 100]
        │       │    (<38 Minor | 38–72 Moderate | >=72 Severe)
        │       └─ Global ResNet-18 whole-image classifier (minor / moderate / severe)
        │
        └──► Stage 5: Dual Repair Cost Estimation (src/cost/)
                ├─ USD Actuarial Branch: 57-feature ColumnTransformer +
                │    HistGradientBoostingRegressor (log1p space) +
                │    LightGBM Quantile Regressors (q05, q50, q95 → 90% PI)
                └─ INR Catalog Branch: PartCatalogCostEstimator on CarDekho
                     (2,525 OEM/OES parts, action selection, single-piece dedup,
                     labour + paint + 18% GST + catalog match range)
```

---

## 4. Verified Benchmarks & Empirical Results

All metrics below are taken directly from saved artifacts in `evaluation/` and verified in `research/research_paper_evidence_and_verification.md`:

| Module / Experiment | Dataset & Split | Verified Key Metrics | Source Artifact |
|---|---|---|---|
| **Stage 1: Damage Detector (YOLOv8n)** | CarDD Test (`N = 374` images, `imgsz=640`) | **mAP50:** `0.6494` (`0.7168` val) · **mAP50-95:** `0.4925` · **Precision:** `0.7012` · **Recall:** `0.6911` · **F1:** `0.6961` · **Latency:** `13.09 ms` (CUDA) | `evaluation/detection/phase4_test_report.json` |
| **Stage 2: Crop Classifier (EfficientNet-B0)** | CarDD Test Crops (`N = 784`, 15% context pad) | **Accuracy:** `94.13%` · **Macro F1:** `0.9539` · **Weighted F1:** `0.9412` · **Latency:** `2.76 ms/crop` | `evaluation/classification/phase5_test_report.json` |
| **Stage 3: Component Engine (10 Panels)** | Human-Validated CarDD Sample (`N = 150`) | **Accuracy:** `87.33%` (`131/150`) · **Macro F1:** `0.8477` · **Weighted F1:** `0.8818` · **`rear_bumper` F1:** `0.571` | `evaluation/component/component_validation_results.json` |
| **Stage 4: Global Severity (ResNet-18)** | `data3a` Test (`N = 245`) | **Accuracy:** `62.04%` · **Macro F1:** `0.6259` · **Latency:** `3.73 ms/img` *(UI display; DSI feeds cost model)* | `evaluation/severity/phase7_severity_report_test.json` |
| **Stage 5: Cost Model (HistGBR + LGBM Quantiles)** | Copart Clean Test (`N = 2,878` lots) | **MAE:** `$4,701.78` · **MedAE:** `$3,048.67` · **RMSE:** `$7,557.87` · **R²:** `0.4528` · **90% PI Coverage (PICP):** `86.62%` | `evaluation/cost/phase9_test_evaluation.json` |
| **Phase 10: Paradigm B vs. Paradigm C** | Copart Test (`N = 2,878`) | **Structured Pipeline (C):** `$4,701.78` MAE (`R²=0.4528`) vs. **Simulated Unstructured Visual Proxy (B):** `$6,877.66` MAE (`R²=-0.0339`) → **`31.64%` lower MAE** | `evaluation/experiments/phase10_key_experiment_report.json` |
| **Adjuster Triage Ablation** | Copart Test (`N = 2,878`) | Metadata only (`19` feats): `R²=0.3774` → Metadata + Triage (`47` feats): `R²=0.4597` (`- $313.66` MAE) | `evaluation/cost/triage_ablation_results.json` |
| **Phase 11: Zero-Shot Cross-Domain Transfer** | VehiDE (`N = 250` images, `501` GT boxes) | **F1:** `0.2724` (`51.29%` of CarDD in-domain F1 `0.531`) · **Est. mAP50:** `0.2587` | `evaluation/generalization/phase11_generalization_report.json` |

---

## 5. Complete Repository & File Structure

### 5.1 High-Level Directory Tree

```text
car-damage-ai/
├── .gitattributes                              # Git LFS tracking for *.pt model weights
├── .gitignore                                  # Excludes __pycache__, venvs, and >5 GB local train/crop caches
├── MODEL_TRAINING_PARAMETERS_AND_THRESHOLDS.md # Hyperparameters, split rules, DSI math, and cutoffs
├── PROJECT_ARCHITECTURE_AND_DATA_FLOW.md       # System dataflow diagram, contracts, and function reference
├── README.md                                   # Main project documentation (this file)
├── README.pdf                                  # Exported PDF copy of initial project README
├── requirements.txt                            # Python runtime dependencies (PyTorch, YOLO, FastAPI, ML)
├── run.bat                                     # Unified Windows launcher (server, menu, check, test, install, clean)
├── submission_guide.md                         # Capstone milestone rubric and defense checklist
├── teacher_questions.md                        # Oral defense Q&A backed by code/JSON evidence
├── 01chat.md                                   # Session log: Phases 1–3 (research, EDA, data prep)
├── 02chat.md                                   # Session log: Phase 5 (crop classifier)
├── 03chat.md                                   # Session log: Frontend v2, currency toggle, GitHub release
├── yolov8n.pt                                  # Base COCO-pretrained YOLOv8 nano weights (6.25 MB, Git LFS)
│
├── app/                                        # Production FastAPI backend & Web UI
│   ├── backend/
│   │   └── main.py                             # FastAPI REST API + static file server
│   └── frontend/
│       ├── index.html                          # 4-view Dark Automotive-Tech dashboard UI
│       ├── style.css                           # Dark theme design system & responsive layout CSS
│       ├── app.js                              # Client state, sample/upload calls, INR/USD toggle, history
│       └── LOGO.png                            # Project brand icon & favicon
│
├── src/                                        # Modular Python source packages
│   ├── detection/                              # Stage 1: YOLOv8n damage localization
│   │   ├── __init__.py
│   │   ├── train_baseline.py                   # Phase 4 YOLOv8n training on CarDD
│   │   ├── evaluate_baseline.py                # CarDD test evaluation, PR/F1 curves & latency benchmark
│   │   └── predict_samples.py                  # Qualitative inference overlay generator
│   ├── classification/                         # Stage 2: Fine-grained crop classification
│   │   ├── __init__.py
│   │   ├── dataset.py                          # Context-padded YOLO crop extractor & transforms
│   │   ├── model.py                            # EfficientNet-B0 / MobileNetV3 / ResNet classifier heads
│   │   ├── train_classifier.py                 # Weighted Cross-Entropy + CosineAnnealingLR trainer
│   │   ├── evaluate_classifier.py              # Test crop metrics & confusion matrix generator
│   │   └── two_stage_infer.py                  # TwoStageDamageDetector (YOLO + 15% pad + EfficientNet-B0)
│   ├── component/                              # Stage 3: Vehicle component identification
│   │   ├── __init__.py
│   │   ├── ontology.py                         # 10-panel ontology, cost multipliers & Copart sector maps
│   │   ├── spatial_geometry.py                 # 2D Gaussian spatial priors (x_c, y_c, w, h)
│   │   ├── visual_model.py                     # Visual substrate feature extractor helper
│   │   ├── identifier.py                       # VehicleComponentIdentifier (rules + prior + HSV taillights)
│   │   ├── evaluate_components.py              # Full test-set component distribution & heatmap report
│   │   └── visualize_detections.py             # 3-stage visual overlay script
│   ├── severity/                               # Stage 4: Severity assessment & DSI scoring
│   │   ├── __init__.py
│   │   ├── dsi.py                              # Mathematical Damage Severity Index (0–100) formulation
│   │   ├── dataset.py                          # data3a stratified image loader
│   │   ├── model.py                            # ResNet-18 / EfficientNet-B0 3-class severity network
│   │   ├── train_severity.py                   # Phase 7 ResNet-18 training on data3a
│   │   ├── evaluate_severity.py                # Phase 7 test evaluation & confusion matrix
│   │   └── assessor.py                         # VehicleSeverityAssessor (global ResNet-18 + instance DSI)
│   ├── cost/                                   # Stage 5: Actuarial USD & CarDekho INR cost engines
│   │   ├── feature_engineering.py              # 57-feature multimodal bridge & brand/body/drivetrain normalizers
│   │   ├── dataset_builder.py                  # Anti-leakage Copart train/val/test builder & ColumnTransformer
│   │   ├── eda_report.py                       # Statistical EDA & cost distribution plots
│   │   ├── train_cost_models.py                # Benchmarks Ridge/RF/XGB/LGBM/HistGBR + Quantile regressors
│   │   ├── evaluate_cost_model.py              # Test MAE/RMSE/R², tier breakdown & PICP calibration
│   │   ├── part_catalog_estimator.py           # PartCatalogCostEstimator (India CarDekho OEM/OES INR engine)
│   │   └── cost_estimator.py                   # RepairCostEstimator unifying USD HistGBR + INR catalog
│   ├── pipeline/                               # End-to-end orchestration & certificate export
│   │   ├── damage_pipeline.py                  # CarDamageAIPipeline orchestrating Stages 1–5 + OpenCV overlay
│   │   ├── report_generator.py                 # InspectionReportGenerator (.json, _annotated.jpg, _summary.md)
│   │   └── demo_pipeline.py                    # CLI demo running pipeline on 3 sample test images
│   ├── experiments/                            # Research validation scripts (Phases 10–12)
│   │   ├── key_research_experiment.py          # Phase 10 Paradigm A vs B vs C benchmark
│   │   ├── generalization_eval.py              # Phase 11 CarDD → VehiDE zero-shot transfer evaluation
│   │   └── error_analysis.py                   # Phase 12 failure mode taxonomy & residual diagnostics
│   └── utils/                                  # Dataset analysis, augmentation & cleaning utilities
│       ├── analyze_datasets.py                 # Phase 2 multi-dataset audit & leakage checks
│       ├── augmentations.py                    # Albumentations & YOLO augmentation policies
│       ├── create_eda_notebook.py              # Generator script for notebooks/01_dataset_eda.ipynb
│       ├── data_preparation.py                 # Phase 3 class weights, VIA→COCO & metadata prep
│       └── Data Cleaning/                      # Standalone modular sanitation suite
│           ├── cardd_cleaner.py                # Validates CarDD YOLO pairs & computes class weights
│           ├── vehide_cleaner.py               # Sanitizes VehiDE VIA polygons (Shoelace area) → COCO JSON
│           ├── severity_cleaner.py             # Audits data3a images & generates severity_metadata.csv
│           ├── copart_cost_cleaner.py          # Deduplicates & outlier-filters Copart listings (19,178 lots)
│           ├── run_all_cleaning.py             # Master runner outputting data_cleaning_run_summary.json
│           └── data_cleaning.md                # Detailed cleaning rationale & math documentation
│
├── scripts/                                    # Ad-hoc validation, ablation & bumper-fix scripts
│   ├── validate_components.py                  # Generates/evaluates 150-instance component benchmark CSV
│   ├── generate_ground_truth_150.py            # Interactive/assisted ground-truth annotator for 150 samples
│   ├── run_triage_ablation.py                  # Measures Copart adjuster triage vs pure metadata contribution
│   ├── evaluate_dsi_on_data3a.py               # Benchmarks heuristic DSI agreement against data3a labels
│   ├── patch_identifier.py                     # Utility patch script used during rear-bumper fix
│   ├── inspect_bumper_samples.py               # Inspects bumper bbox geometry & HSV color profiles
│   ├── check_red_clean.py                      # Evaluates upper-region red taillight pixel percentages
│   ├── test_rear_bumper_clean.py               # Verifies rear-bumper precision/recall after fix
│   └── test_rear_bumper_fix.py                 # Targeted check on rear-bumper ground-truth subset
│
├── tests/                                      # Automated PyTest / unittest suite (17 tests)
│   ├── test_part_catalog_cost.py               # 7 tests for CarDekho INR pricing, dedup & /api/catalog/vehicles
│   ├── test_phase8_cost_dataset.py             # 4 tests for feature engineering, preprocessor & zero leakage
│   ├── test_phase9_cost_model.py               # 4 tests for cost model loading, monotonicity & brand tiers
│   └── test_phase13_pipeline.py                # 2 tests for end-to-end CarDamageAIPipeline & report export
│
├── experiments/                                # YAML experiment configuration definitions
│   ├── experiment_template.yaml                # Base experiment template
│   ├── phase4_baseline_detector.yaml           # YOLOv8n CarDD training config
│   ├── phase5_damage_classifier.yaml           # EfficientNet-B0 crop classifier config
│   ├── phase6_component_identification.yaml    # Component ontology & prior config
│   └── phase7_severity_assessment.yaml         # ResNet-18 data3a severity config
│
├── models/                                     # Trained model checkpoints & training logs
│   ├── detection/phase4_yolov8n_baseline/      # best.pt (5.95 MB), last.pt, args.yaml, results.csv, plots
│   ├── classification/phase5_damage_classifier/# best_classifier.pt (50.12 MB), last_classifier.pt, logs
│   ├── severity/phase7_severity_model/         # best_severity_model.pt (128.8 MB), experiment_record.json
│   └── cost/                                   # best_cost_model.joblib (HGBR), quantile_models.joblib (LGBM)
│
├── weights/
│   └── yolo26n.pt                              # Additional experimental YOLO nano weights (5.29 MB, Git LFS)
│
├── data/                                       # Raw subsets, annotations & processed ML artifacts
│   ├── class_mapping.yaml                      # Canonical CarDD ↔ VehiDE ↔ Severity ↔ Copart mapping
│   ├── annotations/                            # instances_vehide_train.json, instances_vehide_val.json
│   ├── processed/                              # CarDekho INR CSV, Copart clean CSV, .npy splits, .joblib, weights
│   └── Datasets/
│       ├── data.yaml                           # CarDD YOLO configuration (6 classes)
│       ├── 0Train_via_annos.json               # Raw VehiDE training VIA annotations
│       ├── 0Val_via_annos.json                 # Raw VehiDE validation VIA annotations
│       ├── test/                               # Tracked CarDD test split (374 images + 374 YOLO labels)
│       ├── data3a/                             # Tracked severity images (1,383 train + 248 val across 3 classes)
│       └── copart-dataset-main/                # 60 daily Copart CSV/Parquet files (2026-08-14..2026-09-12) + schema
│       # Note: data/Datasets/{train,val}/, data/processed/damage_crops/, data/raw/ are git-ignored (>5 GB)
│
├── evaluation/                                 # Saved evaluation JSONs, confusion matrices & sample overlays
│   ├── detection/                              # phase4_test_report.json, phase4_test_eval/*, phase4_predictions/*
│   ├── classification/                         # phase5_test_report.json, confusion matrix, two_stage_samples/*
│   ├── component/                              # validation CSV/JSON, heatmaps, distribution & annotated_samples/*
│   ├── severity/                               # phase7_severity_report_test.json, confusion matrix
│   ├── cost/                                   # phase8/9 JSONs, triage_ablation_results.json, 7 diagnostic PNGs
│   ├── experiments/                            # phase10_key_experiment_report.json & paradigm comparison PNGs
│   ├── generalization/                         # phase11_generalization_report.json, gap plots, 8 VehiDE samples
│   └── error_analysis/                         # phase12_error_taxonomy.json & 3 residual/stage error PNGs
│
├── reports/                                    # Generated inspection artifacts & dataset audit stats
│   ├── dataset_analysis_stats.json             # Output from Phase 2 dataset audit
│   └── pipeline_samples/                       # 3 complete sample outputs (*_annotated.jpg, *_report.json, *_summary.md)
│
├── notebooks/
│   └── 01_dataset_eda.ipynb                    # Exploratory Data Analysis notebook consuming audit stats
│
└── research/                                   # Phase-by-phase technical & academic documentation (16 docs)
    ├── dataset_investigation.md                # Pre-Phase 2 dataset scoping report
    ├── phase1_literature_review.md … phase14_web_application.md # Full 14-phase research logs
    └── research_paper_evidence_and_verification.md # Code/JSON-verified empirical audit for paper writing
```

---

### 5.2 Detailed File-by-File Guide

<details>
<summary><strong>Root Configuration, Documentation & Launcher Files</strong></summary>

| File | Purpose |
|---|---|
| `run.bat` | Unified Windows launcher supporting `start`/`server`, `menu`, `check`/`diag`, `test`, `install`, `clean`, and `help`, plus `--port` and `--no-reload`. Auto-activates `.venv`/`venv`/`env`, verifies Python ≥ 3.10, clears stale port listeners, and opens the browser. |
| `requirements.txt` | Lists Python dependencies: `torch`, `torchvision`, `ultralytics`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `matplotlib`, `seaborn`, `Pillow`, `albumentations`, `fastapi`, `uvicorn`, `python-multipart`, `tqdm`, `pyyaml`, `requests`, `jupyter`, `ipykernel`. |
| `.gitattributes` | Configures Git LFS (`filter=lfs diff=lfs merge=lfs -text`) for `*.pt` PyTorch weights. |
| `.gitignore` | Ignores Python bytecode, caches, virtualenvs, editor files, and >5 GB local training folders (`data/Datasets/train/`, `val/`, `damage_crops/`, `data/raw/`). |
| `PROJECT_ARCHITECTURE_AND_DATA_FLOW.md` | Deep architectural guide with Mermaid pipeline diagram, 9-step request lifecycle, function-by-function reference, and JSON data contracts. |
| `MODEL_TRAINING_PARAMETERS_AND_THRESHOLDS.md` | Exact hyperparameters, augmentations, anti-leakage split rules, DSI equations, and threshold cutoffs for all 4 trained models. |
| `submission_guide.md` | Capstone assessment timeline, rubric phase deliverables, and defense prep checklist. |
| `teacher_questions.md` | Comprehensive oral/viva Q&A linking spoken answers directly to code lines and JSON outputs. |
| `01chat.md`, `02chat.md`, `03chat.md` | Chronological development session logs documenting milestones from Phases 1–3 through Frontend v2 and GitHub release. |
| `README.pdf` | Earlier PDF snapshot of the project README. |
| `yolov8n.pt` | COCO-pretrained YOLOv8 nano base checkpoint (`6.25 MB`, Git LFS). |

</details>

<details>
<summary><strong>Application Layer (<code>app/</code>)</strong></summary>

| File | Key Contents & Responsibility |
|---|---|
| `app/backend/main.py` | FastAPI app exposing `/api/health` (lazy-load aware), `/api/samples`, `/api/sample/{sample_id}`, `/api/catalog/vehicles` (cached CarDekho make/model directory), and `POST /api/predict` (decodes upload, executes `CarDamageAIPipeline`, returns JSON report + base64 annotated JPEG). Mounts `app/frontend/` at `/`. |
| `app/frontend/index.html` | 4-view SPA (`Inspect`, `Reports`, `Methodology`, `About`), 4-step workflow stepper, 3-column layout (`Input 25% | Viewer 50% | Results 25%`), benchmark preset buttons, drag-and-drop uploader, CarDekho Make/Model selectors, and header/card `₹ INR` / `$ USD` toggles. |
| `app/frontend/app.js` | Manages sample/upload API calls, `/api/catalog/vehicles` dynamic dropdown population, animated 5-stage progress overlay, Annotated vs. Original image toggle, part-level INR/USD breakdown badges, `localStorage` inspection history (`cardamage_history`, max 20), and JSON/JPEG/print export. |
| `app/frontend/style.css` | Dark Automotive-Tech CSS design tokens (`#090909` background, `#151515` surface, `#A3E635` lime accent, `Inter` + `JetBrains Mono`) and responsive breakpoints. |
| `app/frontend/LOGO.png` | Header brand mark and HTML favicon. |

</details>

<details>
<summary><strong>Core Source Packages (<code>src/</code>)</strong></summary>

#### `src/detection/` — Stage 1: Damage Localization
- `train_baseline.py`: Trains `YOLOv8n` on CarDD (`640×640`, cosine LR, Mosaic/MixUp/Copy-Paste augmentations, class-balanced training) and writes `experiment_record.json`.
- `evaluate_baseline.py`: Evaluates `best.pt` on CarDD validation/test splits (`374` test images), exporting PR/F1 curves, confusion matrices, and CUDA inference latency (`13.09 ms`).
- `predict_samples.py`: Generates annotated bounding-box sample images in `evaluation/detection/phase4_predictions/`.

#### `src/classification/` — Stage 2: Fine-Grained Crop Classification
- `dataset.py`: Extracts bounding-box crops with `15%` context padding (`padding_ratio=0.15`) and provides train/eval torchvision transforms for the 6 CarDD classes.
- `model.py`: Defines `DamageClassifier` (`EfficientNet-B0`, `MobileNetV3`, `ResNet` backbones) with dropout (`0.30`), 256-dim projection head, and Weighted Cross-Entropy / Focal Loss support.
- `train_classifier.py`: Trains crop classifier with `AdamW`, `CosineAnnealingLR`, label smoothing (`0.05`), and mixed-precision `GradScaler`.
- `evaluate_classifier.py`: Evaluates test crops (`N=784`), achieving `94.13%` accuracy and `0.9539` Macro F1.
- `two_stage_infer.py`: Implements `TwoStageDamageDetector`, coupling YOLOv8n ROI proposals with context-padded EfficientNet-B0 refinement.

#### `src/component/` — Stage 3: Automotive Component Identification
- `ontology.py`: Defines `VEHICLE_COMPONENTS` (10 panels), `DETERMINISTIC_DAMAGE_MAPPING`, `COMPONENT_COST_WEIGHTS`, and `COMPONENT_TO_COPART_SECTOR`.
- `spatial_geometry.py`: Implements `SpatialComponentPrior` computing 2D Gaussian spatial priors $P(\text{Component} \mid x_c, y_c, w, h)$ with balanced front/rear bumper priors (`0.18`).
- `visual_model.py`: Extracts visual substrate cues (sheet metal, plastic bumper, glass, lamp lens, tire tread) to assist panel differentiation.
- `identifier.py`: Implements `VehicleComponentIdentifier`, fusing deterministic mappings, spatial topology, damage-material affinity weights, and upper-fascia HSV red taillight detection (`>0.5%` red pixels → `rear_bumper`).
- `evaluate_components.py` & `visualize_detections.py`: Produce CarDD component distribution charts, damage-to-component heatmaps, and annotated sample visualizations.

#### `src/severity/` — Stage 4: Severity Assessment & DSI
- `dsi.py`: Implements `compute_instance_dsi(damage_type, component, norm_area, confidence)` returning a $[0, 100]$ score using intrinsic type weight ($0.45$), sub-linear $\sqrt{\text{area}}$ penalty ($0.35$), component criticality ($0.20$), and confidence scaling.
- `dataset.py`, `model.py`, `train_severity.py`, `evaluate_severity.py`: Stratified loader, `DamageSeverityClassifier` (ResNet-18), AMP training on `data3a` (`1,631` images), and test evaluation (`62.04%` accuracy on `N=245`).
- `assessor.py`: Implements `VehicleSeverityAssessor`, combining global ResNet-18 image grading with aggregated instance-level DSI scores.

#### `src/cost/` — Stage 5: Multimodal Actuarial & Catalog Cost Modeling
- `feature_engineering.py`: Implements `categorize_brand`, `normalize_body_style`, `normalize_drivetrain`, `get_sector_cost_weight`, and `extract_cost_features_from_visual_pipeline` (producing the 17 raw / 57 transformed feature vector).
- `dataset_builder.py`: Builds leakage-free train/val/test matrices (`13,424 / 2,876 / 2,878`) fitting `ColumnTransformer` strictly on `X_train`.
- `eda_report.py`: Generates statistical distribution plots, correlation matrices, and cost-by-tier/sector figures in `evaluation/cost/`.
- `train_cost_models.py`: Benchmarks `Ridge`, `RandomForest`, `XGBoost`, `LightGBM`, and `HistGradientBoostingRegressor` (Champion) in $\ln(\text{cost}+1)$ space, plus LightGBM quantile models ($\alpha \in \{0.05, 0.50, 0.95\}$).
- `evaluate_cost_model.py`: Computes test dollar/log metrics, cost-tier error breakdown, top-20 feature importances, and empirical PICP (`86.62%`).
- `part_catalog_estimator.py`: Implements `PartCatalogCostEstimator` using `data/processed/cardekho_part_prices_inr.csv` (`2,525` rows, `22` makes) for part-wise INR estimates (`repaint_polish` / `repair_and_repaint` / `replace`, single-piece deduplication, labour, paint, 18% GST, and uncertainty range).
- `cost_estimator.py`: Implements `RepairCostEstimator`, returning unified USD (`HistGradientBoosting` + 90% PI) and INR (`PartCatalogCostEstimator`) outputs.

#### `src/pipeline/` & `src/experiments/`
- `damage_pipeline.py`: `CarDamageAIPipeline` orchestrates all 5 stages end-to-end, enriches detections with part-wise INR fields, and renders OpenCV severity banners via `_render_annotated_image()`.
- `report_generator.py`: `InspectionReportGenerator.export_report()` writes `<id>_report.json`, `<id>_annotated.jpg`, and `<id>_summary.md`.
- `demo_pipeline.py`: CLI demo exporting sample reports into `reports/pipeline_samples/`.
- `key_research_experiment.py`: Runs Phase 10 Paradigm A (actuarial metadata) vs. B (unstructured visual scalar proxy) vs. C (proposed 5-stage pipeline).
- `generalization_eval.py`: Runs Phase 11 zero-shot evaluation of the CarDD detector on `250` VehiDE images.
- `error_analysis.py`: Runs Phase 12 failure-mode taxonomy across all 5 pipeline stages.

#### `src/utils/` & `src/utils/Data Cleaning/`
- `analyze_datasets.py`: Phase 2 cross-dataset integrity & duplicate audit generating `reports/dataset_analysis_stats.json`.
- `augmentations.py`: Albumentations & YOLO augmentation presets for minority-class copy-paste and photometric jitter.
- `create_eda_notebook.py`: Programmatically generates `notebooks/01_dataset_eda.ipynb`.
- `data_preparation.py`: Phase 3 pipeline for CarDD class weights, VehiDE COCO conversion, `data3a` indexing, and Copart feature cleaning.
- `Data Cleaning/cardd_cleaner.py`, `vehide_cleaner.py`, `severity_cleaner.py`, `copart_cost_cleaner.py`, `run_all_cleaning.py`, `data_cleaning.md`: Modular sanitation scripts with Shoelace polygon validation, outlier clamping (`$100–$150k`, years `1990–2026`), class-weight exports, and `data/processed/data_cleaning_run_summary.json`.

</details>

<details>
<summary><strong>Scripts, Tests, Experiments, Models, Data & Artifacts</strong></summary>

- **`scripts/` (Validation, Ablation & Diagnostics):**
  - `validate_components.py` & `generate_ground_truth_150.py`: Sample 150 CarDD test boxes, assist ground-truth labeling, and compute post-fix component precision/recall/F1.
  - `run_triage_ablation.py`: Quantifies adjuster triage vs. vehicle metadata contribution on the 2,878-lot test split (`evaluation/cost/triage_ablation_results.json`).
  - `evaluate_dsi_on_data3a.py`: Evaluates heuristic DSI vs. whole-image `data3a` validation labels (`25.00%` agreement, `42.3%` zero-detection rate under domain shift).
  - `inspect_bumper_samples.py`, `check_red_clean.py`, `patch_identifier.py`, `test_rear_bumper_clean.py`, `test_rear_bumper_fix.py`: Diagnostic and regression scripts created while implementing and verifying the HSV taillight rear-bumper disambiguation fix.
- **`tests/` (17 Automated Tests):**
  - `test_part_catalog_cost.py` (7 tests): Catalog loading (`2,525` rows, `22` makes), `( With Paint )` filtering, tier/ontology fallback scaling, action selection, single-piece bumper deduplication, dual USD/INR fields, zero-detection handling, and `GET /api/catalog/vehicles`.
  - `test_phase8_cost_dataset.py` (4 tests): Feature engineering, `ColumnTransformer` serialization, anti-leakage checks, and visual bridge extractor.
  - `test_phase9_cost_model.py` (4 tests): `RepairCostEstimator` loading, prediction schema, severity monotonicity, and brand-tier cost differential.
  - `test_phase13_pipeline.py` (2 tests): Full `CarDamageAIPipeline` initialization, end-to-end inspection on a CarDD test image, and report export integrity.
- **`experiments/` & `models/` & `weights/`:**
  - `experiments/*.yaml` store reproducible configs for Phases 4–7.
  - `models/` stores trained checkpoints (`best.pt`, `best_classifier.pt`, `best_severity_model.pt`, `best_cost_model.joblib`, `quantile_models.joblib`), training `results.csv`, `experiment_record.json`, and training plots.
  - `weights/yolo26n.pt` holds an additional experimental YOLO nano weight file tracked via Git LFS.
- **`data/`, `evaluation/`, `reports/`, `notebooks/`, `research/`:**
  - `data/` contains `class_mapping.yaml`, cleaned VehiDE COCO JSONs (`data/annotations/`), 21 processed ML/catalog files (`data/processed/`), the tracked `374`-image CarDD test split (`data/Datasets/test/`), `1,631`-image `data3a` severity set (`data/Datasets/data3a/`), and 60 Copart auction listing files (`data/Datasets/copart-dataset-main/`).
  - `evaluation/` stores all JSON metrics, confusion matrices, PR/F1 curves, residual charts, and sample visualizations across Phases 4–12.
  - `reports/` holds `dataset_analysis_stats.json` and 3 complete `pipeline_samples/` inspection bundles.
  - `notebooks/01_dataset_eda.ipynb` provides interactive EDA over `dataset_analysis_stats.json`.
  - `research/` holds 16 comprehensive Markdown reports (`dataset_investigation.md`, `phase1_literature_review.md` through `phase14_web_application.md`, and `research_paper_evidence_and_verification.md`).

</details>

---

## 6. Technology Stack

- **Language:** Python 3.10+
- **Deep Learning & Vision:** PyTorch, Torchvision (`EfficientNet-B0`, `ResNet-18`), Ultralytics (`YOLOv8n`), OpenCV, Pillow, Albumentations
- **Tabular ML & Actuarial Modeling:** Scikit-learn (`HistGradientBoostingRegressor`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`), LightGBM (quantile regressors), XGBoost, NumPy, Pandas, Joblib
- **Web Backend:** FastAPI, Uvicorn (ASGI), `python-multipart`
- **Web Frontend:** Vanilla HTML5, CSS3 (Dark Automotive-Tech design system), ES6 JavaScript (`Fetch API`, browser `localStorage` report persistence)
- **Testing & Asset Versioning:** PyTest, `unittest`, FastAPI `TestClient`, Git LFS (`*.pt` checkpoints)

---

## 7. Quickstart, Launcher & Testing

### Prerequisites
- Python **3.10+**
- [Git LFS](https://git-lfs.com/) installed before cloning so `.pt` model weights download properly (`git lfs pull` if weights appear as small pointer files).

### Option A: Windows Unified Launcher (`run.bat`)

```bat
:: 1. Install / update Python dependencies
run.bat install

:: 2. Verify Python packages, CUDA availability, model weights, and port 8000
run.bat check

:: 3. Run the automated PyTest suite (17 tests)
run.bat test

:: 4. Start the FastAPI server + Web UI (opens http://127.0.0.1:8000/)
run.bat

:: Optional flags & interactive menu
run.bat --port 8080
run.bat --no-reload
run.bat menu
```

### Option B: Manual CLI Commands (Cross-Platform)

```bash
# Install dependencies
pip install -r requirements.txt

# Run all 17 unit & integration tests (must be run from repository root)
python -m pytest tests/ -v

# Start the web application
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload

# Run the standalone 3-sample CLI pipeline demo (writes to reports/pipeline_samples/)
python src/pipeline/demo_pipeline.py

# Re-run modular data cleaning suite
python "src/utils/Data Cleaning/run_all_cleaning.py"
```

---

## 8. REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Serves the interactive Web UI (`app/frontend/index.html`). |
| `/api/health` | `GET` | Returns server status, active compute device, and model load status (lazy-loaded on first inference). |
| `/api/samples` | `GET` | Lists the 4 pre-configured benchmark vehicle presets (`BMW 3-Series`, `Toyota RAV4`, `Ford F-150`, `Honda Civic`). |
| `/api/sample/{sample_id}` | `GET` | Executes full 5-stage inspection on a pre-loaded test image (`sample_1`–`sample_4`). |
| `/api/catalog/vehicles` | `GET` | Returns the 22 makes, model lists, and row count (`2,525`) from the CarDekho INR catalog. |
| `/api/predict` | `POST` | Accepts multipart form (`file`, `year`, `make`, optional `model`, `bodyStyle`, `drivetrain`, `runsDrives`) and returns the JSON inspection report (USD + INR breakdowns, part-wise repair actions, DSI) and base64-encoded annotated overlay image. |

---

## 9. Datasets, Licensing & Limitations

- **CarDD (Car Damage Detection):** `4,000` annotated images (`2,816` train / `810` val / `374` test) across 6 damage classes (`scratch`, `dent`, `crack`, `glass shatter`, `lamp broken`, `tire flat`). Academic non-commercial license (Wang et al., IEEE T-ITS 2023). *Note:* `train/` and `val/` image folders are `.gitignore`d locally (>5 GB) while `test/` is tracked.
- **VehiDE:** `13,945` images (`11,621` train / `2,324` val VIA polygon JSONs converted to COCO format in `data/annotations/`) used for Phase 11 zero-shot cross-domain transfer evaluation.
- **data3a:** `1,631` vehicle damage images (`minor`, `moderate`, `severe`) used for Stage 4 global ResNet-18 severity benchmarking.
- **Copart Salvage Auction Listings:** `26,144` raw Rebrowser preview rows cleaned to `19,178` unique lots (`13,424` train / `2,876` val / `2,878` test). Because `91.27%` of Copart listings are salvage/total-loss vehicles (`imageUrl` masked as `[PREMIUM]`), training-time visual features were synthetically simulated from adjuster triage tags (`damageDescription`, `runsDrives`) rather than paired pixels.
- **CarDekho India Spare-Parts Catalog:** `2,525` OEM/OES listed part prices across `22` vehicle makes in `data/processed/cardekho_part_prices_inr.csv`, enabling transparent part-wise INR estimates (`Parts + Labour + Paint + 18% GST`).
- **Key Operational Limitation:** Camera-based estimation evaluates visible exterior damage only; concealed mechanical, suspension, ADAS sensor, or unibody frame rail damage cannot be observed without physical teardown.

---

## 10. Development Phases & Roadmap

| Phase | Description | Status |
|---|---|---|
| 1 | Research & Literature Review | ✅ Complete |
| 2 | Dataset Analysis & Quality Audit | ✅ Complete |
| 3 | Data Preparation & Class Weighting | ✅ Complete |
| 4 | Baseline Damage Detector (YOLOv8n) | ✅ Complete |
| 5 | Fine-Grained Damage Classification (EfficientNet-B0) | ✅ Complete |
| 6 | Component Identification (10-Panel Ontology + HSV Taillight Fix) | ✅ Complete |
| 7 | Severity Assessment (ResNet-18 + Mathematical DSI) | ✅ Complete |
| 8 | Repair-Cost Dataset & Multimodal Feature Engineering | ✅ Complete |
| 9 | Cost Model (HistGBR + LightGBM Quantiles) & CarDekho INR Catalog | ✅ Complete |
| 10 | Key Research Experiment (Paradigms A vs. B vs. C) | ✅ Complete |
| 11 | Cross-Dataset Generalization (CarDD → VehiDE) | ✅ Complete |
| 12 | Multi-Stage Error Analysis & Triage Ablation | ✅ Complete |
| 13 | Complete End-to-End Pipeline & Report Exporter | ✅ Complete |
| 14 | Web Application (FastAPI + Dark v2 UI) & Unified Launcher | ✅ Complete |

### Future Scope & Commercialization Roadmap
- **Multi-Angle 360° Fusion:** Aggregate 4–8 exterior photographs (front, rear, flanks, close-ups) to deduplicate multi-view detections into a unified vehicle appraisal.
- **Live Actuarial & OEM Catalog Sync:** Integrate live insurance/parts APIs (Mitchell, Audatex, CCC ONE, or live Indian OEM dealer feeds) for VIN-specific part numbers and regional labour rates.
- **Anti-Fraud & Image Tamper Detection:** Combine EXIF metadata checks with manipulation/deepfake detection for claim integrity.
- **Permissive Commercial Migration & Edge Optimization:** Migrate to Apache-2.0 detection backbones (e.g., RT-DETR) and package with Docker + ONNX Runtime / TensorRT.

### Reproducibility & License

All experiments record dataset versions, hyperparameters, random seeds (`42`), hardware metadata, and evaluation artifacts under `experiments/`, `models/*/experiment_record.json`, and `evaluation/`.

**License:** Academic research project — not for commercial use. Commercial deployment requires proprietary training data and enterprise model licensing.
