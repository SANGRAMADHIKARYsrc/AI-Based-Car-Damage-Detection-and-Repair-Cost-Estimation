# Project Session Log: 05chat — Phase B Cloud-GPU Architecture, Colab Runs & Detection Readiness

**Project:** AI-Based Car Damage Detection and Repair Cost Estimation (`Damage2Cost`)  
**Date:** 2026-12-21  
**Status:** Severity Workstream B2 complete and locked on `data3a` (**79.59% Accuracy / 0.7878 Macro-F1 / 0.8227 QWK** via `ConvNeXt-Small @ 384px + TTA`); full Phase B detection/segmentation/verifier/VeHIDE pipeline built and verified locally (**59 passed** in `pytest tests -v`) at commit `e9e04ce`.

---

## 1. Unified Phase B Planning & Base Paper Benchmarks

1. **Synthesized Cloud-GPU Publication Plan (`docs/superpowers/plans/2026-12-21-phase-b-unified-cloud-plan.md`):**
   - Merged [2026-12-20-cloud-gpu-phase-b-upgrade-plan.md](docs/superpowers/plans/2026-12-20-cloud-gpu-phase-b-upgrade-plan.md) and [PHASE_B_CLOUD_GPU_PUBLICATION_PLAN.md](PHASE_B_CLOUD_GPU_PUBLICATION_PLAN.md).
   - Verified base paper benchmark targets in `Capstone/`:
     - **CarDD (`Wang et al. 2023`, `DCN+`):** Box `AP50 78.8` / `AP 60.6` / `AP_S 37.1`; Mask `AP50 77.7` / `AP 57.0`; undamaged clean-car test protocol (`374` damaged + `500` clean).
     - **CDDM (`Peng et al. 2025`, `MVA-CDD`):** `3,107` train / `632` val / `675` test distant+close-up pairs; `25.2% AP50^seg` (components), `30.9% AP50^seg` (scratches/dents/cracks).
     - **Kulkarni et al. (2024):** CarDekho used-car `AdaBoost` `R² = 0.9271` with heuristic `5%–50%` damage discounts.
   - Enforced strict anti-leakage rules (`val`-only threshold tuning, group-disjoint splits by `car_id`/`vehicle_id`, SHA-256 + pHash deduplication, single-model vs ensemble separation, Stage-2 kill-switch, and full `2,324`-image VeHIDE protocol).

---

## 2. Phase B Modules Built & Verified (59 Passed Locally)

1. **Dataset Prep, Integrity & Official COCO Evaluator:**
   - `src/utils/prepare_cardd_seg.py`: CarDD COCO polygon-to-YOLO-seg converter (`convert_cardd_coco_to_yolo_seg`) with rasterized IoU quality gate, plus `link_images_for_yolo_split` (hardlinks inside a real `images/` directory so Ultralytics resolves sibling `labels/` cleanly).
   - `src/utils/prepare_cddm.py`: Strict `car_id`-disjoint split builder for CDDM pairs.
   - `src/utils/dataset_manifest.py`: SHA-256 exact and perceptual pHash near-duplicate detector across splits.
   - `src/detection/evaluate_coco_ap.py`: Official `pycocotools` Box & Mask AP (`AP`, `AP50`, `AP75`, `AP_S`, `AP_M`, `AP_L`, per-class AP) and clean-car negative specificity evaluator.

2. **Cloud Segmentation Models & SAHI+WBF Inference:**
   - Custom P2/4 high-resolution micro-defect configs: `configs/phase_b/yolo26_seg_p2.yaml` (`Segment26`) and `configs/phase_b/yolo11_seg_p2.yaml` (`Segment`).
   - `src/detection/train_cloud_detector.py`: Scale-resolving trainer (`yolo26-seg-p2`, `yolo11-seg-p2`, `rtdetr-l`), Albumentations glare/blur/flip augmentations, `nbs=64` gradient accumulation for T4, `save_period=10`, `.training_complete` marker + `last.pt` auto-resume (`is_run_complete`, `mark_run_complete`), and COCO prediction JSON exporter.
   - `src/detection/sahi_wbf_infer.py`: Overlapping tile slicing + `ensemble-boxes` Weighted Boxes Fusion.

3. **Stage-2 Kill-Switch Verifier, Multi-View Fusion & Pixel Panel Overlap:**
   - `src/classification/train_fp_verifier.py`: 7-class (`6 damage + background_fp`) 4-channel RGB+Sobel `SobelFPVerifier`, `PredictedCropDataset`, `fit_fp_verifier_model`, `predict_crop_probs_by_image`, `load_coco_boxes_by_filename`, and `compare_detector_vs_verified_e2e`.
   - `src/multiview/cddm_fusion.py`: ORB+RANSAC view homography estimation with determinant/inlier gating and non-warped score-fusion fallback.
   - `src/component/panel_segmenter.py` & `src/component/identifier.py`: Pixel damage-to-panel overlap $S(i, k)$ (`assign_panels_by_mask_overlap`) supporting multi-panel paint blending with spatial-affinity fallback.

4. **Severity Upgrades, Full VeHIDE COCO, Residual Pricing & Colab Automation:**
   - `src/severity/ordinal.py`, `src/severity/dataset.py`, `src/severity/train_severity.py`, `src/severity/evaluate_severity.py`: Added `convnext_small`, `swin_t`, `efficientnet_v2_s`, `MultimodalCoralSeverity`, `384px` gentle `RandAugment`, differential backbone LR (`--backbone-lr-mult`), 3-epoch linear warmup + cosine decay, gradient clipping (`max_norm=1.0`), Windows-to-Linux backslash normalization, and balanced `0.5 * QWK + 0.5 * Macro-F1` selection.
   - `src/severity/eval_ensemble.py`: Horizontal-flip TTA + validation-tuned probability blending (NLL tie-broken).
   - `src/experiments/generalization_eval.py`: Added `evaluate_vehide_coco` supporting all `2,324` VeHIDE validation images while excluding `mat_bo_phan` and reporting absent `tire flat`.
   - `src/cost/residual_pricing.py`: `ResidualCatalogPricer` combining deterministic catalog/paint/labour pricing with CatBoost log-residual regression, Split Conformal intervals, and leakage-checked `GroupKFold` CV.
   - `requirements-colab.txt`, `scripts/build_phase_b_colab_notebook.py`, `notebooks/phase_b_colab_master.ipynb` (11 validated cells), and `tests/test_colab_notebook_cells.py` (AST syntax check + live Ultralytics `YOLODataset` load check):
     - Auto-enforces GPU check, `git reset --hard origin/main`, `sys.modules` purge, Git LFS binary fallback via `media.githubusercontent.com`, and zero-upload `kagglehub` dataset download (`nasimetemadi/car-damage-detection` for CarDD COCO polygons + `hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection` for VehiDE).

---

## 3. Verified Cloud GPU Results & Bug Fixes Across Colab Runs (`Tesla T4`, `14.56 GB VRAM`)

### A. Severity Track (`data3a`, `test n = 245`) — **COMPLETE & LOCKED**
- **Base Paper CE ResNet-18 (`224px`):** `62.04%` Acc | `0.6259` Macro-F1 | `0.5951` QWK | `0.4163` MAE | `3.67%` extreme error
- **Phase A CORAL ResNet-18 (`224px`):** `70.61%` Acc | `0.7045` Macro-F1 | `0.7354` QWK | `0.3143` MAE | `2.04%` extreme error
- **Colab Untuned `lr=0.0003` (`72bc423`):** `ConvNeXt-Small @ 384px` dropped to `67.35%` Acc (`0.7234` QWK) & `Swin-T @ 384px` dropped to `57.55%` Acc (`0.5860` QWK) — diagnosed as excessive LR without gradient clipping/warmup.
- **Colab Tuned Single Models (`0273450`, differential LR + warmup + grad clip + composite selector):**
  - `Swin-T @ 384px`: `68.57%` Acc | `0.6559` Macro-F1 | `0.7729` QWK | `0.3224` MAE | `0.82%` extreme err
  - `EfficientNetV2-S @ 384px`: **`77.14%` Acc** (`+6.53 pp`) | **`0.7713` Macro-F1** | **`0.8196` QWK** | `0.2327` MAE | **`0.41%` extreme err**
  - `ConvNeXt-Small @ 384px`: **`78.37%` Acc** (`+7.76 pp`) | **`0.7811` Macro-F1** | **`0.8238` QWK** | `0.2245` MAE | `0.82%` extreme err (`minor 0.8466`, `moderate 0.6710`, `severe 0.8256`)
- **Colab Tuned + Horizontal-Flip TTA (`1e4c1ed`, val-selected weight `1.0` on `convnext_small@384`):**
  - **`ConvNeXt-Small @ 384px + TTA`:** **`79.59%` Accuracy** (`+8.98 pp` vs Phase A, `+17.55 pp` vs Base CE) | **`79.50%` Balanced Acc** | **`0.7878` Macro-F1** | **`0.8227` QWK** | **`0.2204` Ordinal MAE** | **`1.63%` Extreme Err**.

### B. Detection Track Debugging (`be50598` → `e9e04ce`) & Performance Bottleneck
- **`be50598`:** Auto-downloaded full CarDD (`2,816` train / `810` val / `374` test) via `kagglehub`, instantiated `YOLO26m_seg_p2` (`24,760,790` params, `280.8 GFLOPs` @ 640px, `420/1132` transferred weights), failed scanning labels because Ultralytics resolved the directory symlink into Kaggle cache.
- **`ce3e752` & `e9e04ce`:** Fixed directory symlink (`link_images_for_yolo_split` using hardlinks + Ultralytics `YOLODataset` test passing), added `.training_complete` resume guard, added `git reset --hard origin/main` + `sys.modules` cache purge (`59 passed` locally).
- **Speed / Timeout Observation on Free Colab Tesla T4:** Running `yolo26m-seg-p2` at `imgsz=1024` (~`719 GFLOPs`/img) with `batch=4` ran slowly (~2+ hrs) and hit an error/timeout on single T4. Measured lighter alternatives: `yolo26s-seg-p2` (`11,021,654` params) and standard `yolo26s-seg` (`11,505,800` params).

### C. GitHub Sync (`765ff38`, `d6e2bbb`, `04e8ce5`), Local Benchmark & P2 Mask Fix
- **Pulled Remote Colab Commits & LFS Weight onto PC:** Synced `origin/main` commits `765ff38` (Colab CarDD + VehiDE setup), `d6e2bbb` (`yolo26s-seg-p2 @ 800px` notebook edit), and `04e8ce5` (`models/detection/yolo26s_seg_p2_800/weights/best.pt`, `106.35 MiB` via Git LFS).
- **Checkpoint & Local 374-Image CarDD Test Evaluation (`yolo26s_seg_p2_800/weights/best.pt`):**
  - Training stopped at `epoch: 15` (`best_fitness: 0.41705` at `epoch: 14`, `4374.04s` ~73 min on T4): checkpoint train metrics reported Box `mAP50 = 0.61157`, Box `mAP50-95 = 0.41705`, **Mask `mAP50 = 2e-05`**, **Mask `mAP50-95 = 0.0`**.
  - Local 374-image CarDD `test` bbox COCO evaluation (`imgsz=800, conf=0.001`): `AP = 0.3998`, **`AP50 = 0.5911`**, `AP75 = 0.4291`, `AP_S = 0.0169`, `AP_M = 0.1229`, `AP_L = 0.4118` (per-class `AP50`: `dent 0.4467`, `scratch 0.4870`, `crack 0.1788`, `glass shatter 0.9360`, `lamp broken 0.7205`, `tire flat 0.7775`).
  - Kept `models/detection/phase4_yolov8n_baseline/weights/best.pt` (`0.6494` Box `mAP50`, `0.4925` `mAP50-95`) active locally rather than promoting the incomplete Epoch-14 checkpoint.
- **Root-Caused & Fixed `Mask mAP50 = 2e-05` Proto-Stride Bug:**
  - Passing `[19, 22, 25, 28]` (`P2/4` as `x[0]`) to `Segment`/`Segment26` made `Proto`/`Proto26` output `imgsz // 2` prototypes (`(128, 128)` at `256px`), whereas Ultralytics `SegmentationValidator.postprocess` assumes stride-4 prototypes (`imgsz = [4 * x for x in proto.shape[2:]]`), scaling validation boxes 2x wrong (`Mask fraction inside own bbox = 0.4804`).
  - Updated `configs/phase_b/yolo11_seg_p2.yaml` and `configs/phase_b/yolo26_seg_p2.yaml` to P2-enriched `[22, 25, 28]` (`Segment`/`Segment26`), restoring stride-4 prototypes (`(64, 64)` at `256px`), preserving PANet `P2/4 -> P3/8` fusion, and cutting T4 per-epoch runtime; enforced via `tests/test_cloud_detector_configs.py`.
- **Upgraded Colab Pipeline (`p2v2`) & Local Verification:** Updated `scripts/build_phase_b_colab_notebook.py` (`yolo26s_seg_p2v2_800` on T4 `< 20 GB`, `yolo26m_seg_p2v2_1024` on L4/A100 `>= 20 GB` so Drive won't resume the old `p2` checkpoint), regenerated `notebooks/phase_b_colab_master.ipynb`, and passed the full suite (`59 passed, 10 warnings` in `pytest tests -v`).

### D. Remaining Phase B Code Deliverables, Kaggle `T4 x2` DDP Notebook & Table Compiler
- **Image-Level Bootstrap 95% CIs (`src/detection/evaluate_coco_ap.py`):** Added `bootstrap_coco_ap_ci` and `paired_bootstrap_coco_diff_ci` via `COCOeval.evalImgs` resampling (`tests/test_coco_evaluator.py`).
- **CDDM Multi-View Trainer & Evaluator (`src/multiview/evaluate_cddm.py`, `src/multiview/train_cddm_fusion.py`):** Built `build_cddm_yolo_seg_from_coco` (`car_id`-disjoint), paired branch trainer, and `evaluate_cddm_multiview_predictions` comparing `distant_only`, `score_fused`, and confidence-gated `homography_gated` modes (`tests/test_cddm_alignment.py`).
- **Harmonized `CarDD + VeHIDE` Domain Adaptation (`src/detection/train_domain_adapted.py`):** Added `build_harmonized_cardd_vehide_dataset` and `train_domain_adapted_detector` excluding `mat_bo_phan`, prefixing `cardd_`/`vehide_` filenames to avoid collisions, and keeping `VeHIDE val` isolated (`tests/test_vehide_mapping.py`).
- **Multi-Panel Paint-Blend Discount (`src/cost/part_catalog_estimator.py`):** Added `MULTI_PANEL_PAINT_BLEND_DISCOUNT` (`20%` secondary-panel booth clearcoat blend discount when painting $\ge 2$ distinct paintable panels on one vehicle; `tests/test_part_catalog_cost.py`).
- **Automated Benchmark Compiler (`src/experiments/compile_benchmark_tables.py`):** Reads Phase A & Phase B JSON reports directly into `evaluation/phase_b/compiled_summary.json` and IEEEtran LaTeX `evaluation/phase_b/compiled_tables.tex` (`tests/test_compile_benchmark_tables.py`).
- **Dual Cloud Execution Ready (`notebooks/phase_b_kaggle_t4x2.ipynb` + upgraded `notebooks/phase_b_colab_master.ipynb`):** Built `scripts/build_phase_b_kaggle_notebook.py` for unattended `GPU T4 x2` DDP (`device="0,1"`, `yolo26m_seg_p2v2_1024` / `yolo11m_seg_p2v2_1024` / `rtdetr_l_1024`, native `/kaggle/input` datasets + `kagglehub` fallback), updated Colab master notebook with bootstrap CIs, clean-car evaluation, Workstream A4 domain adaptation, and table compilation; verified all **64 passed, 10 warnings in `pytest tests -v`**.

---

## 4. Agenda to Continue Next Session

1. **Execute Cloud GPU Runs (Zero Local Code Changes Needed):**
   - Run either **Kaggle `GPU T4 x2`** (`notebooks/phase_b_kaggle_t4x2.ipynb`, unattended 12h DDP at `1024px`) **or Google Colab** (`notebooks/phase_b_colab_master.ipynb`, auto-scaled `s@800px` on T4 / `m@1024px` on L4/A100).
2. **Pull Reports & Compile Final Paper Tables:** Sync Drive/Kaggle `reports/*.json` into `evaluation/phase_b_reports/`, re-run `python src/experiments/compile_benchmark_tables.py`, integrate generated tables/CIs into `research/conference_manuscript.tex`, and compile final IEEE conference PDF.
