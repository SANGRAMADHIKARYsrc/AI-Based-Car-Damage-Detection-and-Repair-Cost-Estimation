# AI-Based Car Damage Detection and Repair Cost Estimation

**B.Tech CSE (AI/ML) Capstone Research Project** — An explainable, end-to-end **5-Stage Vision-Actuarial Pipeline** and interactive web application that detects external vehicle damage from photographs, classifies fine-grained damage types, identifies affected body panels, quantifies structural severity via a **Damage Severity Index (DSI)**, and estimates repair costs in both **INR (₹, India CarDekho OEM/OES spare-parts catalog)** and **USD ($, Copart actuarial regressor with 90% prediction intervals)**.

---

## Table of Contents

- [1. Research Question & Core Hypothesis](#1-research-question--core-hypothesis)
- [2. Recent Updates & Project Evolution](#2-recent-updates--project-evolution)
- [3. System Architecture & 5-Stage Pipeline](#3-system-architecture--5-stage-pipeline)
- [4. Verified Benchmarks & Empirical Results](#4-verified-benchmarks--empirical-results)
- [5. Complete Repository & File Structure](#5-complete-repository--file-structure)
  - [5.1 Directory Tree Overview](#51-directory-tree-overview)
  - [5.2 Detailed Module & File Reference](#52-detailed-module--file-reference)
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

```text
Vehicle Photo + Metadata (Year, Make, Model, Body, Drivetrain, Operability)
        │
        ├──► Stage 1: YOLOv8n Localizer (src/detection/)
        │       └─ Bounding boxes [x1, y1, x2, y2] (conf >= 0.25, IoU 0.45)
        │
        ├──► Stage 2: EfficientNet-B0 Classifier (src/classification/)
        │       └─ 15% padded ROIs → 6 classes: dent, scratch, crack,
        │          glass shatter, lamp broken, tire flat
        │
        ├──► Stage 3: Component Ontology (src/component/)
        │       └─ Rules + 2D spatial priors + damage affinity + HSV
        │          taillight detection → 10 panels + Copart loss sector
        │
        ├──► Stage 4: Severity Assessment (src/severity/)
        │       ├─ Instance DSI in [0, 100] (<38 Min | 38-72 Mod | >=72 Sev)
        │       └─ Global ResNet-18 classifier (minor / moderate / severe)
        │
        └──► Stage 5: Dual Repair Cost Estimation (src/cost/)
                ├─ USD Actuarial: 57-feature ColumnTransformer +
                │    HistGradientBoostingRegressor (log1p) +
                │    LightGBM Quantiles (q05, q50, q95 → 90% PI)
                └─ INR Catalog: PartCatalogCostEstimator (CarDekho,
                     2,525 parts, action choice, single-piece dedup,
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

### 5.1 Directory Tree Overview

```text
car-damage-ai/
├── .gitattributes
├── .gitignore
├── MODEL_TRAINING_PARAMETERS_AND_THRESHOLDS.md
├── PROJECT_ARCHITECTURE_AND_DATA_FLOW.md
├── README.md
├── README.pdf
├── requirements.txt
├── run.bat
├── submission_guide.md
├── teacher_questions.md
├── 01chat.md
├── 02chat.md
├── 03chat.md
├── yolov8n.pt                    # Base COCO YOLOv8n weights (Git LFS)
│
├── app/                          # FastAPI Backend & Dark v2 Web UI
│   ├── backend/
│   │   └── main.py
│   └── frontend/
│       ├── LOGO.png
│       ├── app.js
│       ├── index.html
│       └── style.css
│
├── src/                          # Modular Pipeline Source Packages
│   ├── detection/                # Stage 1: YOLOv8n damage detector
│   │   ├── __init__.py
│   │   ├── evaluate_baseline.py
│   │   ├── predict_samples.py
│   │   └── train_baseline.py
│   ├── classification/           # Stage 2: EfficientNet-B0 classifier
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── evaluate_classifier.py
│   │   ├── model.py
│   │   ├── train_classifier.py
│   │   └── two_stage_infer.py
│   ├── component/                # Stage 3: 10-panel spatial ontology
│   │   ├── __init__.py
│   │   ├── evaluate_components.py
│   │   ├── identifier.py
│   │   ├── ontology.py
│   │   ├── spatial_geometry.py
│   │   ├── visual_model.py
│   │   └── visualize_detections.py
│   ├── severity/                 # Stage 4: DSI formula & ResNet-18
│   │   ├── __init__.py
│   │   ├── assessor.py
│   │   ├── dataset.py
│   │   ├── dsi.py
│   │   ├── evaluate_severity.py
│   │   ├── model.py
│   │   └── train_severity.py
│   ├── cost/                     # Stage 5: USD HistGBR & INR catalog
│   │   ├── cost_estimator.py
│   │   ├── dataset_builder.py
│   │   ├── eda_report.py
│   │   ├── evaluate_cost_model.py
│   │   ├── feature_engineering.py
│   │   ├── part_catalog_estimator.py
│   │   └── train_cost_models.py
│   ├── pipeline/                 # End-to-end orchestration & export
│   │   ├── damage_pipeline.py
│   │   ├── demo_pipeline.py
│   │   └── report_generator.py
│   ├── experiments/              # Phases 10-12 research scripts
│   │   ├── error_analysis.py
│   │   ├── generalization_eval.py
│   │   └── key_research_experiment.py
│   └── utils/                    # Audit, augmentation & data cleaning
│       ├── analyze_datasets.py
│       ├── augmentations.py
│       ├── create_eda_notebook.py
│       ├── data_preparation.py
│       └── Data Cleaning/
│           ├── cardd_cleaner.py
│           ├── copart_cost_cleaner.py
│           ├── data_cleaning.md
│           ├── run_all_cleaning.py
│           ├── severity_cleaner.py
│           └── vehide_cleaner.py
│
├── scripts/                      # Validation, ablation & diagnostics
│   ├── check_red_clean.py
│   ├── evaluate_dsi_on_data3a.py
│   ├── generate_ground_truth_150.py
│   ├── inspect_bumper_samples.py
│   ├── patch_identifier.py
│   ├── run_triage_ablation.py
│   ├── test_rear_bumper_clean.py
│   ├── test_rear_bumper_fix.py
│   └── validate_components.py
│
├── tests/                        # Automated PyTest suite (17 tests)
│   ├── test_part_catalog_cost.py
│   ├── test_phase8_cost_dataset.py
│   ├── test_phase9_cost_model.py
│   └── test_phase13_pipeline.py
│
├── experiments/                  # YAML experiment configurations
│   ├── experiment_template.yaml
│   ├── phase4_baseline_detector.yaml
│   ├── phase5_damage_classifier.yaml
│   ├── phase6_component_identification.yaml
│   └── phase7_severity_assessment.yaml
│
├── models/                       # Saved checkpoints & training logs
│   ├── detection/phase4_yolov8n_baseline/
│   ├── classification/phase5_damage_classifier/
│   ├── severity/phase7_severity_model/
│   └── cost/
│
├── weights/                      # Additional experimental weights
│   └── yolo26n.pt
│
├── data/                         # Datasets, mappings & ML artifacts
│   ├── class_mapping.yaml
│   ├── annotations/              # Cleaned VehiDE COCO JSON exports
│   ├── processed/                # CarDekho INR CSV, Copart, .joblib
│   └── Datasets/                 # CarDD test, data3a, Copart, VehiDE
│       ├── 0Train_via_annos.json
│       ├── 0Val_via_annos.json
│       ├── data.yaml
│       ├── copart-dataset-main/  # 60 daily CSV/Parquet + schema
│       ├── data3a/               # 1,631 severity images (3 classes)
│       └── test/                 # 374 CarDD test images + labels
│
├── evaluation/                   # Metrics JSONs, plots & overlays
│   ├── classification/
│   ├── component/
│   ├── cost/
│   ├── detection/
│   ├── error_analysis/
│   ├── experiments/
│   ├── generalization/
│   └── severity/
│
├── reports/                      # Audit stats & sample report bundles
│   ├── dataset_analysis_stats.json
│   └── pipeline_samples/
│
├── notebooks/
│   └── 01_dataset_eda.ipynb
│
└── research/                     # Phase docs & IEEE journal manuscripts
    ├── dataset_investigation.md
    ├── phase1_literature_review.md ... phase14_web_application.md
    ├── research_paper_evidence_and_verification.md
    └── journal_manuscript.{tex,md,docx,pdf}  # Standard IEEE journal paper (LaTeX, MD, DOCX, PDF)
```

> **Note on `.gitignore`d Data:** Local training image folders (`data/Datasets/train/`, `data/Datasets/val/`, `data/processed/damage_crops/`, `data/raw/`) exceed 5 GB and are excluded from Git, while benchmark splits (`data/Datasets/test/`, `data3a/`, `copart-dataset-main/`), processed tabular artifacts, and Git LFS weights (`*.pt`) are tracked.

---

### 5.2 Detailed Module & File Reference

#### 5.2.1 Root Files, Launchers & Core Documentation

| File | Purpose & Responsibility |
|---|---|
| `run.bat` | Unified Windows launcher supporting `start`/`server`, `menu`, `check`/`diag`, `test`, `install`, `clean`, and `help` (`--port`, `--no-reload`). Auto-activates `.venv`/`venv`/`env`, verifies Python 3.10+, clears stale port bindings, and opens the Web UI. |
| `requirements.txt` | Python dependencies (`torch`, `torchvision`, `ultralytics`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `matplotlib`, `seaborn`, `Pillow`, `albumentations`, `fastapi`, `uvicorn`, `python-multipart`, `tqdm`, `pyyaml`, `requests`, `jupyter`, `ipykernel`). |
| `.gitattributes` | Tracks `*.pt` model weights in Git LFS (`filter=lfs diff=lfs merge=lfs -text`). |
| `.gitignore` | Excludes bytecode, virtualenvs, IDE files, and >5 GB local training/crop folders (`data/Datasets/train/`, `val/`, `damage_crops/`, `data/raw/`). |
| `PROJECT_ARCHITECTURE_AND_DATA_FLOW.md` | Full architecture specification: Mermaid diagram, 9-step inference lifecycle, function-by-function API docs, and JSON data contracts. |
| `MODEL_TRAINING_PARAMETERS_AND_THRESHOLDS.md` | Training hyperparameters, data augmentations, anti-leakage split protocol, DSI equations, and threshold cutoffs for all 4 models. |
| `submission_guide.md` | Capstone evaluation rubric, phase deliverables, and defense presentation checklist. |
| `teacher_questions.md` | Comprehensive viva / oral defense Q&A backed by exact source lines and evaluation JSON numbers. |
| `01chat.md`, `02chat.md`, `03chat.md` | Session progress logs covering Phases 1–3, Phase 5 classification, and the Frontend v2 / GitHub release. |
| `README.md` & `README.pdf` | Primary project documentation and its PDF export. |
| `yolov8n.pt` | Base COCO-pretrained YOLOv8 nano checkpoint (`6.25 MB`, Git LFS). |

#### 5.2.2 Web Application (`app/`)

| File | Purpose & Responsibility |
|---|---|
| `app/backend/main.py` | FastAPI server exposing `GET /api/health` (lazy-load aware), `GET /api/samples`, `GET /api/sample/{sample_id}`, `GET /api/catalog/vehicles` (cached CarDekho make/model directory), and `POST /api/predict` (runs `CarDamageAIPipeline`, returns report JSON + base64 annotated JPEG). Serves `app/frontend/` at `/`. |
| `app/frontend/index.html` | Dark Automotive-Tech 4-view SPA (`Inspect`, `Reports`, `Methodology`, `About`), 4-step stepper, 3-column workspace (`25% / 50% / 25%`), 4 demo presets, drag-and-drop uploader, CarDekho Make/Model dropdowns, and `₹ INR` / `$ USD` toggles. |
| `app/frontend/app.js` | Frontend controller handling `/api/catalog/vehicles`, `/api/sample/{id}`, `/api/predict`, 5-stage progress animation, Annotated/Original image tabs, part-wise INR/USD cost badges, `localStorage` report history (`cardamage_history`), and JSON/JPEG/print export. |
| `app/frontend/style.css` | Dark theme CSS tokens (`#090909` bg, `#151515` surface, `#A3E635` lime accent, `Inter` + `JetBrains Mono`) and responsive grid rules. |
| `app/frontend/LOGO.png` | Brand icon displayed in header, footer, and browser favicon. |

#### 5.2.3 Core Source Packages (`src/`)

**Stage 1 — Damage Localization (`src/detection/`)**

| File | Purpose & Responsibility |
|---|---|
| `__init__.py` | Package marker and module docstring for Phase 4 detection tools. |
| `train_baseline.py` | Trains `YOLOv8n` on CarDD (`640×640`, cosine LR, Mosaic/MixUp/Copy-Paste, smoothed class weights) and saves `experiment_record.json`. |
| `evaluate_baseline.py` | Evaluates `best.pt` on CarDD val/test splits (`374` test images), generating PR/F1 curves, confusion matrices, and CUDA latency (`13.09 ms`). |
| `predict_samples.py` | Generates qualitative bounding-box predictions in `evaluation/detection/phase4_predictions/`. |

**Stage 2 — Fine-Grained Crop Classification (`src/classification/`)**

| File | Purpose & Responsibility |
|---|---|
| `__init__.py` | Package exports for Phase 5 classification utilities. |
| `dataset.py` | Extracts bounding-box crops with `15%` context padding (`padding_ratio=0.15`) and defines train/eval torchvision transforms for 6 CarDD classes. |
| `model.py` | `DamageClassifier` (`EfficientNet-B0`, `MobileNetV3`, `ResNet`) with `0.30` dropout, 256-dim linear head, and Weighted Cross-Entropy / Focal Loss. |
| `train_classifier.py` | Trains crop classifier with `AdamW`, `CosineAnnealingLR`, label smoothing (`0.05`), and mixed-precision `GradScaler`. |
| `evaluate_classifier.py` | Benchmarks test crops (`N = 784`), achieving `94.13%` accuracy and `0.9539` Macro F1 with confusion matrix output. |
| `two_stage_infer.py` | `TwoStageDamageDetector` coupling YOLOv8n ROI detection with context-padded EfficientNet-B0 classification. |

**Stage 3 — Vehicle Component Identification (`src/component/`)**

| File | Purpose & Responsibility |
|---|---|
| `__init__.py` | Package exports for Phase 6 component reasoning. |
| `ontology.py` | Canonical 10-panel ontology (`VEHICLE_COMPONENTS`), `DETERMINISTIC_DAMAGE_MAPPING`, `COMPONENT_COST_WEIGHTS`, and `COMPONENT_TO_COPART_SECTOR`. |
| `spatial_geometry.py` | `SpatialComponentPrior` estimating $P(\text{Component} \mid x_c, y_c, w, h)$ via 2D Gaussian priors (balanced `0.18` front/rear bumper priors). |
| `visual_model.py` | Extracts visual substrate cues (sheet metal, plastic bumper, glass, lamp lens, tire tread) for ambiguous panel disambiguation. |
| `identifier.py` | `VehicleComponentIdentifier` fusing deterministic rules, spatial priors, damage-material affinity weights, and upper-fascia HSV red taillight detection. |
| `evaluate_components.py` | Evaluates component distribution and damage-to-component heatmaps across CarDD test detections. |
| `visualize_detections.py` | Produces multi-layer annotated overlays in `evaluation/component/annotated_samples/`. |

**Stage 4 — Damage Severity Assessment (`src/severity/`)**

| File | Purpose & Responsibility |
|---|---|
| `__init__.py` | Package exports for Phase 7 severity scoring. |
| `dsi.py` | `compute_instance_dsi()` computing $[0, 100]$ severity from intrinsic damage weight ($0.45$), $\sqrt{\text{area}}$ penalty ($0.35$), component criticality ($0.20$), and confidence. |
| `dataset.py` | Stratified `data3a` PyTorch dataset loader (`minor`, `moderate`, `severe`). |
| `model.py` | `DamageSeverityClassifier` (ResNet-18 / EfficientNet-B0 backbones with 3-class head). |
| `train_severity.py` | Phase 7 ResNet-18 training on `data3a` (`70/15/15` stratified split, AMP). |
| `evaluate_severity.py` | Evaluates ResNet-18 on `data3a` test split (`N = 245`, `62.04%` accuracy) and plots confusion matrix. |
| `assessor.py` | `VehicleSeverityAssessor` combining global ResNet-18 whole-image grading with aggregated instance-level DSI scores. |

**Stage 5 — Actuarial USD & CarDekho INR Cost Estimation (`src/cost/`)**

| File | Purpose & Responsibility |
|---|---|
| `feature_engineering.py` | `categorize_brand`, `normalize_body_style`, `normalize_drivetrain`, `get_sector_cost_weight`, and `extract_cost_features_from_visual_pipeline` (17 raw / 57 transformed features). |
| `dataset_builder.py` | Leakage-free Copart train/val/test split builder (`13,424 / 2,876 / 2,878`) fitting `ColumnTransformer` strictly on `X_train`. |
| `eda_report.py` | Generates cost distribution, brand tier, sector, and feature correlation plots in `evaluation/cost/`. |
| `train_cost_models.py` | Benchmarks `Ridge`, `RandomForest`, `XGBoost`, `LightGBM`, and `HistGradientBoostingRegressor` in $\ln(\text{cost}+1)$ space plus LightGBM quantile models ($\alpha \in \{0.05, 0.50, 0.95\}$). |
| `evaluate_cost_model.py` | Computes test MAE/RMSE/R², cost-tier error breakdown, top-20 feature importances, and 90% prediction interval coverage (`86.62%`). |
| `part_catalog_estimator.py` | `PartCatalogCostEstimator` mapping detections and make/model/year against `cardekho_part_prices_inr.csv` (`2,525` rows, `22` makes) for part-wise INR estimates, action selection, single-piece deduplication, labour, paint, and 18% GST. |
| `cost_estimator.py` | `RepairCostEstimator` unifying the USD `HistGradientBoosting` + quantile engine with `PartCatalogCostEstimator` INR outputs. |

**Pipeline Orchestration & Research Experiments (`src/pipeline/`, `src/experiments/`)**

| File | Purpose & Responsibility |
|---|---|
| `src/pipeline/damage_pipeline.py` | `CarDamageAIPipeline` orchestrating Stages 1–5 end-to-end, attaching part-wise INR details, and drawing OpenCV severity banners via `_render_annotated_image()`. |
| `src/pipeline/report_generator.py` | `InspectionReportGenerator.export_report()` writing `<id>_report.json`, `<id>_annotated.jpg`, and `<id>_summary.md`. |
| `src/pipeline/demo_pipeline.py` | CLI runner generating 3 complete sample inspection bundles in `reports/pipeline_samples/`. |
| `src/experiments/key_research_experiment.py` | Phase 10 empirical comparison of Paradigm A (actuarial metadata), Paradigm B (unstructured visual scalar proxy), and Paradigm C (5-stage pipeline). |
| `src/experiments/generalization_eval.py` | Phase 11 zero-shot transfer benchmark evaluating the CarDD detector on `250` VehiDE images. |
| `src/experiments/error_analysis.py` | Phase 12 failure-mode taxonomy across all 5 pipeline stages and cost residual diagnostics. |

**Utilities & Data Cleaning (`src/utils/`, `src/utils/Data Cleaning/`)**

| File | Purpose & Responsibility |
|---|---|
| `src/utils/analyze_datasets.py` | Phase 2 multi-dataset integrity audit writing `reports/dataset_analysis_stats.json`. |
| `src/utils/augmentations.py` | Albumentations & YOLO augmentation configs for minority-class oversampling and photometric jitter. |
| `src/utils/create_eda_notebook.py` | Generator script that builds `notebooks/01_dataset_eda.ipynb`. |
| `src/utils/data_preparation.py` | Phase 3 setup for CarDD class weights, VehiDE VIA→COCO conversion, `data3a` indexing, and Copart prep. |
| `src/utils/Data Cleaning/cardd_cleaner.py` | Verifies CarDD image/label pairs and computes inverse-frequency, sqrt, and ENS class weights. |
| `src/utils/Data Cleaning/vehide_cleaner.py` | Filters degenerate VehiDE polygons (Shoelace area) and exports COCO JSONs to `data/annotations/`. |
| `src/utils/Data Cleaning/severity_cleaner.py` | Audits `data3a` images with PIL and generates `data/processed/severity_metadata.csv`. |
| `src/utils/Data Cleaning/copart_cost_cleaner.py` | Deduplicates `lotId`, enforces cost (`$100–$150k`) & year (`1990–2026`) bounds, and splits `19,178` Copart records. |
| `src/utils/Data Cleaning/run_all_cleaning.py` | Master runner executing all 4 cleaners and saving `data/processed/data_cleaning_run_summary.json`. |
| `src/utils/Data Cleaning/data_cleaning.md` | Documentation detailing cleaning pipelines, Shoelace/ENS math, and CLI execution. |

#### 5.2.4 Validation Scripts (`scripts/`), Tests (`tests/`) & Experiment Configs (`experiments/`)

| Category | File(s) | Purpose & Responsibility |
|---|---|---|
| **Component Validation** | `scripts/validate_components.py`<br>`scripts/generate_ground_truth_150.py` | Sample 150 CarDD test boxes, assist ground-truth labeling, and compute post-fix component accuracy (`87.33%`) & Macro F1 (`0.8477`). |
| **Ablation & DSI Audits** | `scripts/run_triage_ablation.py`<br>`scripts/evaluate_dsi_on_data3a.py` | Quantify adjuster-triage contribution (`evaluation/cost/triage_ablation_results.json`) and benchmark heuristic DSI against `data3a` labels. |
| **Bumper Fix Diagnostics** | `scripts/inspect_bumper_samples.py`<br>`scripts/check_red_clean.py`<br>`scripts/patch_identifier.py`<br>`scripts/test_rear_bumper_clean.py`<br>`scripts/test_rear_bumper_fix.py` | Diagnostic, HSV taillight red-percentage, patching, and regression scripts used to fix `rear_bumper` vs. `front_bumper` confusion. |
| **Automated Tests (`tests/`)** | `test_part_catalog_cost.py` (7 tests)<br>`test_phase8_cost_dataset.py` (4 tests)<br>`test_phase9_cost_model.py` (4 tests)<br>`test_phase13_pipeline.py` (2 tests) | 17 PyTest / `unittest` tests covering CarDekho INR lookup, `( With Paint )` filtering, single-piece dedup, `/api/catalog/vehicles`, feature anti-leakage, cost monotonicity, and full end-to-end inspection + report export. |
| **Configs (`experiments/`)** | `experiment_template.yaml`<br>`phase4_baseline_detector.yaml`<br>`phase5_damage_classifier.yaml`<br>`phase6_component_identification.yaml`<br>`phase7_severity_assessment.yaml` | Reproducible YAML specifications capturing model architectures, hyperparameters, datasets, and seeds for Phases 4–7. |

#### 5.2.5 Models (`models/`, `weights/`), Datasets (`data/`), Evaluation (`evaluation/`), Reports & Research

| Folder / File | Contents & Responsibility |
|---|---|
| `models/detection/phase4_yolov8n_baseline/` | Trained YOLOv8n weights (`weights/best.pt` `5.95 MB`, `weights/last.pt`), `args.yaml`, `experiment_record.json`, `results.csv`, and batch label/training plots. |
| `models/classification/phase5_damage_classifier/` | Trained EfficientNet-B0 checkpoints (`best_classifier.pt` `50.12 MB`, `last_classifier.pt` `16.84 MB`), `experiment_record.json`, `results.csv`, `results.png`. |
| `models/severity/phase7_severity_model/` | Trained ResNet-18 severity checkpoint (`best_severity_model.pt` `128.8 MB`), `experiment_record.json`, `results.csv`, `results.png`. |
| `models/cost/` | Champion `best_cost_model.joblib` (`HistGradientBoostingRegressor`) and `quantile_models.joblib` (LightGBM `q05`/`q50`/`q95`). |
| `weights/yolo26n.pt` | Additional experimental YOLO nano checkpoint (`5.29 MB`, Git LFS). |
| `data/class_mapping.yaml` & `data/annotations/` | Cross-dataset taxonomy (`CarDD ↔ VehiDE ↔ Severity ↔ Copart`) plus cleaned COCO JSONs (`instances_vehide_train.json`, `instances_vehide_val.json`). |
| `data/processed/` | 21 processed artifacts: `cardekho_part_prices_inr.csv` (`2,525` rows), `copart_repair_cost_clean.csv`, `cost_features_{train,val,test}.csv`, `cost_features_metadata.json`, `cost_preprocessor.joblib`, `.npy` train/val/test tensors, `class_weights.{json,yaml}`, `severity_metadata*.csv`, `data_cleaning_run_summary.json`. |
| `data/Datasets/` | `data.yaml`, VehiDE VIA JSONs (`0Train_via_annos.json`, `0Val_via_annos.json`), tracked CarDD test split (`test/` — 374 images + labels), `data3a/` (`1,631` images), and `copart-dataset-main/` (`60` daily CSV/Parquet files `2026-08-14..2026-09-12` + `schema.json`). |
| `evaluation/` | Saved metrics JSONs (`phase4_test_report.json`, `phase5_test_report.json`, `component_validation_results.json`, `phase6_component_report_test.json`, `phase7_severity_report_test.json`, `phase8_dataset_report.json`, `phase9_benchmark_results.json`, `phase9_test_evaluation.json`, `triage_ablation_results.json`, `phase10_key_experiment_report.json`, `phase11_generalization_report.json`, `phase12_error_taxonomy.json`), confusion matrices, curves, plots, and sample visualizations across `detection/`, `classification/`, `component/`, `severity/`, `cost/`, `experiments/`, `generalization/`, and `error_analysis/`. |
| `reports/` & `notebooks/` | `reports/dataset_analysis_stats.json`, 3 complete sample inspection bundles in `reports/pipeline_samples/` (`*_annotated.jpg`, `*_report.json`, `*_summary.md`), and `notebooks/01_dataset_eda.ipynb`. |
| `research/` | All 16 phase/audit Markdown reports (`dataset_investigation.md`, `phase1`–`phase14`, `research_paper_evidence_and_verification.md`) plus standard IEEE two-column journal manuscript deliverables: `journal_manuscript.tex`, `journal_manuscript.md`, `journal_manuscript.docx`, and `journal_manuscript.pdf`. |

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

:: 2. Verify packages, CUDA availability, weights, and port 8000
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

# Run the 3-sample CLI pipeline demo (writes to reports/pipeline_samples/)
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
