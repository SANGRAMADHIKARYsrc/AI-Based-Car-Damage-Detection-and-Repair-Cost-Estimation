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
- **Dual Cloud Execution Ready (`notebooks/phase_b_kaggle_t4x2.ipynb` + upgraded `notebooks/phase_b_colab_master.ipynb`):** Built `scripts/build_phase_b_kaggle_notebook.py` for unattended `GPU T4 x2` DDP (`device="0,1"`, `m`/`s` scaling, native `/kaggle/input` datasets + `kagglehub` fallback), updated Colab master notebook with bootstrap CIs, clean-car evaluation, Workstream A4 domain adaptation, and table compilation.
- **Kaggle `T4 x2` Failure Diagnosis & DDP / Storage Fixes:**
  - **Root causes caught on Kaggle Version #2 (`474.7s` failure, `Output: 500 files`):**
    1. `train_cloud_detector.py` wrote `_scaled_configs` YAML inside `run_dir` (`save_dir`), which Ultralytics `generate_ddp_command()` unconditionally deletes (`shutil.rmtree(trainer.save_dir)`) right before spawning DDP workers -> `FileNotFoundError` in workers (`test_scaled_yaml_stored_outside_run_dir_for_ddp_safety`). Moved scaled YAMLs to `project_dir/_scaled_configs/<run_name>`.
    2. Kaggle notebook wrote cloned repo + `8,000` CarDD files to `/kaggle/working/`, overflowing Kaggle's 500-file output cap, and `link_images_for_yolo_split` fell back to copying ~2 GB across `/kaggle/input` -> `/kaggle/working` because `os.link` fails cross-device. Moved scratch data/repo to `/tmp/` and added per-file `symlink_to` fallback in `prepare_cardd_seg.py`.
    3. `DET_BATCH=16` (`8`/T4) at `yolo26m-seg-p2v2 @ 1024px` (`27.6M` params) exceeded `14.56 GB` T4 VRAM; switched `T4 x2` defaults to `yolo26s_seg_p2v2_1024` / `yolo11s_seg_p2v2_1024` / `rtdetr_l_800` at `batch=8` (`4`/T4, measured `~2.19 GB` at `b=2` on `s@1024`) plus `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`.
    4. `notebookdba60f70f4` Version #1 exposed `BackendError: New Datasets cannot be attached in non-interactive sessions` from `kagglehub.dataset_download()` when `nasimetemadi/car-damage-detection` COCO files weren't attached via `+ Add Input`. Replaced `kagglehub.dataset_download()` in `phase_b_kaggle_t4x2.ipynb` with `download_kaggle_dataset_zip()` (`https://www.kaggle.com/api/v1/datasets/download/<slug>` HTTP ZIP streaming into `/tmp/` with `.zip` cleanup; `test_download_kaggle_dataset_zip_streams_and_cleans_zip`).
  - Verified full test suite after all fixes: **`66 passed, 11 warnings in 79.29s`** (`pytest tests -v`).

### E. Kaggle `T4 x2` Results (`notebook4ce927c570`), WBF/SAHI Ablations, Pipeline & Paper Upgrade
- **All 3 Cloud Models Trained to Completion (`f48b464` -> `VehicleDamagePhaseB/` synced to `evaluation/phase_b_reports/` & `models/detection/phase_b_*`):**
  - **`YOLO26s-seg-P2v2 (1024px)` (`65/65` epochs, `8749.29s` on `2x T4`, `11.61M` params, `61.93 ms/img` / `16.1 FPS` on laptop RTX 2050):**
    - CarDD `test` ($N=374$) official `pycocotools`: **Box `AP = 0.5741`** (`95% CI: [0.5476, 0.6080]`), **Box `AP50 = 0.7704`** (`[0.7376, 0.8073]`), `AP75 = 0.6058`, `AP_S = 0.3122`, **Crack `AP50 = 0.5115`** (`AP = 0.2387`); **Mask `AP = 0.5531`**, **Mask `AP50 = 0.7614`** (`AP75 = 0.5476`, `AP_S = 0.2306`).
    - Paired bootstrap vs Phase A `YOLOv8n (640)` (`COCOeval AP = 0.5091, AP50 = 0.6955, 38.3 FPS`): **`+0.0650 AP` (`[+0.0488, +0.0831]`), `+0.0749 AP50` (`[+0.0495, +0.1008]`)**.
  - **`YOLO11s-seg-P2v2 (1024px)` (`65/65` epochs, `10.24M` params, `19.3 FPS` RTX 2050):** Box `AP = 0.5575`, `AP50 = 0.7313`; Mask `AP = 0.5161`, `AP50 = 0.7000`, `crack AP50 = 0.4084`.
  - **`RT-DETR-L (800px)` (`50/50` epochs, `32.82M` params, `10.3 FPS` RTX 2050):** Box `AP = 0.4874`, `AP50 = 0.6241`, `AP_S = 0.2611`, `crack AP50 = 0.2969`.
  - **Full `2,324`-Image VeHIDE Zero-Shot `COCOeval` (excluding `448` `mat_bo_phan`, `5,587` mapped anns):** `YOLO26s-seg-P2v2` scored `AP = 0.0973`, `AP50 = 0.1851` (`glass shatter 0.4837`, `lamp broken 0.1523`, `dent 0.1278`, `scratch 0.0906`, `crack 0.0710`).
- **Honest WBF / SAHI / Stage-2 Kill-Switch Verification on Local CarDD `test`:**
  - `WBF (Y26s + Y11s)` (`val`-weighted): `AP = 0.5790` (`+0.0049`, CI `[-0.0072, +0.0183]`), `AP50 = 0.7656`.
  - `WBF (Y26s + Y11s + RT-DETR-L)`: dropped to `AP = 0.4376` (`AP50 = 0.5937`) due to dense DETR queries.
  - `SAHI+WBF (Y26s, slice=640, overlap=0.25)`: dropped to `AP = 0.4196` (`AP50 = 0.7279`, `219.9 ms/img` = `4.5 FPS`) from tiling across large panel boxes.
  - **Stage-2 E2E F1 Kill-Switch on `YOLO26s-seg-P2v2` (`conf=0.25`):** `575/785` matched detections, S1 crop acc `0.9670` vs EffNet `0.9600`, **S1 E2E F1 = `0.6875`** vs **S2 = `0.6777`** -> retired GT-trained `EfficientNet-B0` default override.
- **Pipeline, Tables & Manuscript Updated:**
  - Promoted `models/detection/phase_b_yolo26s_seg_p2v2_1024/weights/best.pt` as default in `CarDamageAIPipeline` (`src/pipeline/damage_pipeline.py`) with mask pixel area (`mask_area_ratio`) feeding DSI/cost, semi-transparent mask rendering, and `use_stage2_classifier=False`; fixed RGB PIL wrapping in `src/detection/sahi_wbf_infer.py`.
  - Compiled `evaluation/phase_b/compiled_summary.json` & `compiled_tables.tex`, verified **`66 passed, 10 warnings in 108.14s`** (`pytest tests -v`), and integrated all verified tables/numbers into `research/conference_manuscript.tex`.

---

## 4. Remaining Optional / Follow-Up Steps

1. **Pull Colab Severity Reports (`79.59%` `data3a`):** Copy `MyDrive/VehicleDamagePhaseB/reports/*.json` into `evaluation/phase_b_reports/` and run `python src/experiments/compile_benchmark_tables.py` to populate Table `tab:phaseb_severity` with the saved `ConvNeXt-Small @ 384px + TTA` metrics.
2. **Optional Cloud Runs & Paper Compilation:** Run Workstream A4 (`CarDD + VeHIDE` multi-domain training) + Gate G3 `SobelFPVerifier` on Colab/Kaggle if desired, complete licensed `CDDM` / workshop paired-invoice collection, and compile `research/conference_manuscript.tex` to IEEE PDF.
