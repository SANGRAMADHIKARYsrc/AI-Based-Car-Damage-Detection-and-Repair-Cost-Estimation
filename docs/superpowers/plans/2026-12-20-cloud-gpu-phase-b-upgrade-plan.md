# Cloud GPU (Google Colab) Phase B/C Upgrade Plan — Maximum Accuracy & Reputed-Venue Benchmarking

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development once the plan is approved and Colab access/datasets are ready. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the vision, component-segmentation, severity, and cross-domain benchmarks of **Damage2Cost** on Google Colab Cloud GPUs (T4/L4/A100) to surpass or rival the baseline papers in `Capstone/` (`Wang et al. CarDD 2023`, `Peng et al. CDDM 2025`, `Ma et al. 2024`, `Kulkarni et al. 2024`, `Sahu et al. 2024`) with pixel-level masks, high-precision metrics, and reproducible multi-seed artifacts.

**Architecture:** Develop and unit-test all new training/evaluation scripts locally in this repo (`src/`, `configs/`, `notebooks/colab_cloud_training.ipynb`), push clean code to GitHub (`SANGRAMADHIKARYsrc/AI-Based-Car-Damage-Detection-and-Repair-Cost-Estimation`), execute heavy GPU trainings (`1024px` instance segmentation, P2 high-resolution heads, `RT-DETR`, `ConvNeXt/Swin` CORAL, `CDDM` multi-view alignment, and full `VeHIDE` evaluation) on Google Colab backed by Google Drive persistent storage, and pull verified checkpoints + evaluation JSONs back to local Git/LFS for paper integration.

**Tech Stack:** Google Colab (T4 16GB / L4 24GB / A100 40GB), Google Drive persistence, Python 3.10+, PyTorch 2.4+, Ultralytics 8.4+ (`yolo26-p2`, `yolo26-seg`, `yolo11-seg`, `rtdetr-l`), `timm`, `torchvision` (`convnext_small`, `swin_t`, `efficientnet_b2`), `sahi`, `albumentations`, `pycocotools`, `ensemble-boxes` (WBF), `catboost`, `shap`.

**Spec:** [conference_upgrade_blueprint.md](file:///C:/Users/ASUS/.gemini/antigravity/brain/b8c15c19-3f87-49ce-947f-b7e5c43f2a52/conference_upgrade_blueprint.md) & [04chat.md](file:///c:/Users/ASUS/OneDrive/Desktop/Antigravity/Capstone%20Project/car-damage-ai/04chat.md)

---

## Target Benchmarks to Beat (Derived Directly from `Capstone/` Base Papers)

| Benchmark / Dataset | Base Paper Target to Beat | Our Current Baseline | Target Upgrade Strategy |
|---|---|---|---|
| **CarDD Detection (`N=374` test)** | `Wang et al. (2023)` `DCN+ (R101)`: Box `AP50 = 78.8`, `AP = 60.6`, `AP_S = 37.1`, `crack AP = 29.6` | `YOLOv8n (640)`: Box `AP50 = 64.94`, `AP = 49.25`, `crack AP = 13.62` | `YOLO26/11-seg` + `P2` head + `1024px` + Focal/Varifocal + `RT-DETR-L` + SAHI/WBF |
| **CarDD Segmentation (`N=374` test)** | `Wang et al. (2023)` `DCN+ (R101)`: Mask `AP50 = 77.7`, Mask `AP = 57.0` | None (boxes only) | Convert CarDD COCO polygon masks → YOLO-seg; train `-seg` + mask evaluation |
| **CarDD Spoof Rejection (`+500` clean)** | `Wang et al. (2023)` Table VI (`449/500` filtered, `10` FP) | Untested on undamaged negatives | Hard-negative training + Stage-2 background rejection class |
| **CDDM Multi-View (`N=675` test pairs)** | `Peng et al. (2025)` `MVA-CDD`: Component `AP50^seg = 25.2%` (`9.4` mAP), Severity `AP50^seg = 30.9%` (`11.1` mAP) | Single-view heuristic (`150` CarDD boxes) | Download public `CDDM`; multi-view `YOLO11-seg/Mask2Former` + homography score fusion |
| **Severity (`data3a` test `N=245`)** | Base CE `ResNet-18`: `62.04%` Acc, `0.5951` QWK (Phase A `CORAL ResNet-18`: `70.61%`, `0.7354` QWK) | `70.61%` Acc, `0.7354` QWK | `ConvNeXt-Small` / `Swin-Tiny` CORAL at `384px` + mask-area fusion (`≥78–82%` Acc, `QWK ≥ 0.80`) |
| **Stage 2 E2E Refinement (`CarDD` `N=374`)** | Must strictly beat detector-only E2E F1 | `0.5948` (hurts vs `0.6007` YOLO-only) | Train on predicted boxes + `7th` `background_fp` class + Sobel edge channel |
| **Cross-Domain `VeHIDE` (`N=2,324` val)** | Reproducible full-split COCO AP (not 250-img estimate) | `250` imgs, `0.2724` F1, est. `mAP50 = 0.2587` | Full `2,324` COCO `AP50`/`AP` + `CarDD + VeHIDE` domain adaptation |
| **INR Repair Cost (`CarDekho` / Bills)** | `Kulkarni et al. (2024)` `5–50%` heuristic discounts | Unvalidated `2,525`-part catalog (`Copart R²=0.4598`, CQR `90.17%` PICP) | Fill `roof`/`quarter_panel` catalog + `200–500` real workshop paired invoice validation |

---

## Global Constraints

- **Zero Fabrication / Zero Tuning on Test:** All hyperparameters, confidence thresholds, SAHI overlaps, WBF weights, and CQR calibration factors are tuned strictly on `val` splits; `test` splits run once per finalized configuration.
- **No Leakage Across Vehicle/Repair IDs:** `CDDM` must remain split by `car_id` (matching `3,107 / 632 / 675`); `CarDD` must preserve exact `2,816 / 810 / 374` splits; any workshop paired dataset must group all photos of one vehicle/invoice into the same split.
- **Preserve Existing Baselines:** Never overwrite Phase 4/5/7/9 baseline checkpoints (`models/detection/phase4_yolov8n_baseline`, `models/severity/phase7_severity_model`, `models/severity/phase7_ordinal_model`, `models/cost/best_cost_model.joblib`). Write all Phase B/C checkpoints under `models/<stage>/phase_b_*`.
- **Single-Model vs. Ensemble Fairness:** When reporting WBF ensembles or SAHI tiling, always publish **both** single-model speed/accuracy (`FPS`, `Params`, `GFLOPs`, `VRAM`) and ensemble/SAHI speed/accuracy separately so comparisons with `CarDD` (`DCN+`) and `MVA-CDD` (`SOLOv2`) remain transparent.
- **Local ↔ Colab Reproducibility:** Every Colab training cell saves `experiment_record.json`, `results.csv`, `weights/best.pt`, and `pycocotools` evaluation JSON directly to Google Drive so session timeouts never lose results.

## Review Focus

- **CarDD Polygon-to-YOLO Conversion Integrity:** Dropping degenerate polygons or mis-normalizing coordinates during CarDD COCO-mask → YOLO-seg conversion silently ruins `Mask AP`; write unit tests verifying exact mask area & IoU round-trip.
- **SAHI Duplicate Box & Latency Explosion:** Uncalibrated SAHI slice overlap (`>0.3`) inflates false positives on undamaged regions and cuts FPS by `6–10×`; enforce `val`-tuned NMM/NMS thresholds and measure end-to-end wall-clock latency including slicing.
- **Class Mapping Mismatch on VeHIDE (`mat_bo_phan`) & CDDM (`9 parts × 3 severities`):** Unmapped VehiDE missing-part labels (`mat_bo_phan`) or inconsistent class indices skew AP; verify exact class-index assertions in unit tests before evaluation.
- **Stage-2 Crop Background Leakage:** Evaluating Stage 2 only on GT boxes gave misleading `94.13%` accuracy while hurting E2E F1 (`0.5948` vs `0.6007`); all Stage-2 tests must assert E2E full-image precision, recall, and F1 on Stage-1 predictions.
- **Colab Runtime / Drive Sync & Git LFS:** `.pt` weights exceed GitHub's 100 MB limit if not tracked by Git LFS; ensure every new `.pt` model uses Git LFS and Drive sync checks MD5/file existence before starting multi-hour runs.

---

### Task 1: Colab Cloud GPU Harness, Drive Sync & Dataset Preparation Scripts

**Files:**
- Create: `notebooks/colab_cloud_training.ipynb`
- Create: `src/utils/prepare_cardd_seg.py`
- Create: `src/utils/prepare_cddm.py`
- Test: `tests/test_dataset_converters.py`

**Interfaces:**
- Produces `convert_cardd_coco_to_yolo_seg(coco_json: Path, images_dir: Path, out_labels_dir: Path) -> dict`
- Produces `prepare_cddm_splits(cddm_root: Path, out_dir: Path) -> dict` (verifies disjoint `car_id` across train/val/test)

- [ ] **Step 1: Write failing tests** in `tests/test_dataset_converters.py` testing:
  - `convert_cardd_coco_to_yolo_seg` converts synthetic COCO polygon `[[x1,y1,x2,y2,...]]` to normalized `[0,1]` YOLO-seg line (`cls x1 y1 x2 y2 ...`) and skips `<3`-point degenerate polygons.
  - `prepare_cddm_splits` raises `ValueError` if any `car_id` overlaps between `train`, `val`, and `test`.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_dataset_converters.py -v` -> FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `src/utils/prepare_cardd_seg.py` and `src/utils/prepare_cddm.py`**, ensuring exact preservation of CarDD 6-class IDs (`0: dent, 1: scratch, 2: crack, 3: glass shatter, 4: lamp broken, 5: tire flat`) and CDDM `9 components × 3 severities` ontology.
- [ ] **Step 4: Build `notebooks/colab_cloud_training.ipynb`** containing modular Colab cells:
  1. Check GPU (`nvidia-smi` for T4/L4/A100), mount Google Drive (`/content/drive/MyDrive/Damage2Cost/`), clone/pull GitHub repo, `pip install -q ultralytics>=8.4 sahi albumentations timm pycocotools ensemble-boxes catboost shap`.
  2. Link or download `CarDD` (train/val/test + 500 undamaged negatives), `CDDM` (`git clone https://github.com/SCUT-CCNL/CDDM`), `VehiDE`, and `data3a` into `/content/datasets/` with checksum validation.
  3. Modular run cells for Tasks 2–8 saving checkpoints + JSON reports back to Drive.
- [ ] **Step 5: Run tests & verify:** `pytest tests/test_dataset_converters.py -v` -> PASS.

---

### Task 2: Stage 1 Cloud Detection & Segmentation Upgrade (Target: Beat `CarDD` `78.8` Box `AP50` / `57.0` Mask `AP`)

**Files:**
- Create: `configs/phase_b_yolo26_seg_p2.yaml`
- Create: `src/detection/train_cloud_detector.py`
- Create: `src/detection/evaluate_coco_ap.py` (exact `pycocotools` Box & Mask `AP`, `AP50`, `AP75`, `AP_S`, `AP_M`, `AP_L` + per-class AP matching `CarDD` Table IV–V!)
- Test: `tests/test_coco_evaluator.py`

**Interfaces:**
- Produces `evaluate_coco_predictions(gt_coco_json: Path, pred_coco_json: Path, iou_type: str = "bbox") -> dict`
- Produces `filter_undamaged_images(model, clean_images_dir: Path, conf_thresh: float) -> dict`

- [ ] **Step 1: Write failing tests** in `tests/test_coco_evaluator.py` verifying:
  - `evaluate_coco_predictions` returns exact `AP`, `AP50`, `AP75`, `AP_S`, `AP_M`, `AP_L`, and per-class `AP` on a 3-image synthetic COCO fixture.
  - Perfect predictions score `AP == 1.0`, `AP50 == 1.0`.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_coco_evaluator.py -v` -> FAIL.
- [ ] **Step 3: Implement `src/detection/evaluate_coco_ap.py` and `src/detection/train_cloud_detector.py`** supporting:
  - Custom `configs/phase_b_yolo26_seg_p2.yaml` combining Ultralytics `yolo26-p2` stride-4 high-resolution feature pyramid with segmentation head (`-seg`) for thin `crack` and `scratch` masks.
  - `albumentations` physics augmentations (synthetic specular highlight glare streaks, motion blur, HSV shift, scale jitter) + minority copy-paste (`crack`, `tire flat`).
  - Controlled Colab training runs (`imgsz=1024`, `epochs=150`, `patience=25`, `close_mosaic=15`, `AMP=True`):
    1. `YOLO11s-seg` (`1024px`)
    2. `YOLO26s-seg` & `YOLO26m-seg` (`1024px`)
    3. `YOLO26-p2` / `YOLO26-seg-p2` (`1024px`, stride-4 small-defect focus)
    4. `RT-DETR-L` / `RT-DETR-ResNet50` (`1024px`, transformer detector baseline)
  - Hard-negative inclusion (`500` clean car photos split disjointly for val/test clean-car false-alarm evaluation matching `CarDD` Section V-G).
- [ ] **Step 4: Run unit tests locally:** `pytest tests/test_coco_evaluator.py -v` -> PASS.
- [ ] **Step 5: Execute on Colab L4/A100 GPU**, saving `evaluation/detection/phase_b_cardd_coco_benchmark.json` (comparing Box `AP`/`AP50`/`AP_S` & Mask `AP`/`AP50` directly against `CarDD` `DCN+`).

---

### Task 3: Validation-Tuned SAHI Tiling & Weighted Boxes Fusion (WBF)

**Files:**
- Create: `src/detection/sahi_wbf_infer.py`
- Test: `tests/test_sahi_wbf.py`

**Interfaces:**
- Produces `run_sahi_and_wbf_predict(models: list, image_path: Path, slice_size: int = 512, overlap: float = 0.20, wbf_iou: float = 0.55) -> dict`

- [ ] **Step 1: Write failing tests** in `tests/test_sahi_wbf.py` verifying:
  - Full-frame + SAHI tile predictions merge cleanly via WBF without duplicate overlapping boxes (`IoU > 0.55` collapsed) and track wall-clock inference time.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_sahi_wbf.py -v` -> FAIL.
- [ ] **Step 3: Implement `src/detection/sahi_wbf_infer.py`** and sweep `slice_size ∈ {512, 640}`, `overlap ∈ {0.15, 0.25}` strictly on **CarDD `val` (`N=810`)** on Colab to verify whether SAHI + WBF (`YOLO-seg-P2` + `RT-DETR-L`) improves `AP_S` and `crack AP` cleanly over single-model `1024px`.
- [ ] **Step 4: Run once on locked CarDD `test` (`N=374`) and `+500` clean negatives**, recording single-model vs. SAHI/WBF latency (`ms`/image) and `FPS` side-by-side.

---

### Task 4: Stage 2 Background-Aware Predicted-Crop Verifier (Fix Negative E2E Finding)

**Files:**
- Create: `src/classification/train_fp_verifier.py`
- Modify: `src/classification/dataset.py` (optional 4th Sobel/Laplacian edge channel + predicted-box crop extraction)
- Test: `tests/test_fp_verifier.py`

**Interfaces:**
- Produces `extract_predicted_crops_with_background(detector_weights: Path, split_images_dir: Path, split_labels_dir: Path, out_dir: Path, fg_iou: float = 0.50, bg_iou: float = 0.15) -> pd.DataFrame`

- [ ] **Step 1: Write failing tests** in `tests/test_fp_verifier.py` verifying:
  - Predicted boxes with `IoU >= 0.50` map to ground-truth damage class (`0..5`) and boxes with `IoU < 0.15` map to `class 6: background_fp`.
  - 4-channel RGB+Edge tensor builder outputs `(4, 224, 224)` finite normalized tensors.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_fp_verifier.py -v` -> FAIL.
- [ ] **Step 3: Implement `src/classification/train_fp_verifier.py`**, train `ConvNeXt-Tiny` / `EfficientNet-B2` 7-class verifier (`6` damage classes + `background_fp`) on **Stage-1 predicted crops** from CarDD train/val on Colab (`10%` padding, verified optimal in Phase A).
- [ ] **Step 4: Verify E2E Gain on CarDD Test (`N=374`) + `500` Clean Cars:** Confirm via `evaluate_predicted_crops.py` that Stage 2 now **strictly improves** full-image E2E F1 and precision over detector-only predictions (only keep Stage 2 in final pipeline if E2E F1 strictly improves!).

---

### Task 5: Stage 3 & Multi-View Benchmark on Public `CDDM` (Target: Beat `Peng et al. MVA-CDD 2025`)

**Files:**
- Create: `src/multiview/train_cddm_fusion.py`
- Create: `src/multiview/evaluate_cddm.py`
- Test: `tests/test_cddm_alignment.py`

**Interfaces:**
- Produces `align_and_fuse_views(closeup_preds: list, distant_preds: list, homography: np.ndarray | None, alpha: float = 0.85, iou_thresh: float = 0.30) -> list`

- [ ] **Step 1: Write failing tests** in `tests/test_cddm_alignment.py` verifying:
  - Homography / mask-overlap cross-view fusion projects close-up damage masks onto distant-view panel predictions and corrects misclassified isolated close-up panel labels while preserving mask shapes.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_cddm_alignment.py -v` -> FAIL.
- [ ] **Step 3: Train & evaluate on Colab using `CDDM` (`3,107 train / 632 val / 675 test pairs`):**
  1. Train single-view `YOLO11m-seg` / `YOLO26m-seg` baselines on CDDM component (`9` classes) and severity (`3` classes) masks.
  2. Train our cross-view fusion module combining close-up defect masks + distant-view panel context (`SegFormer-B2` / `YOLO26-seg` + geometric alignment score fusion).
  3. Evaluate on exact `CDDM` test (`675` pairs) using `CDDM`'s exact `mAP` and `AP50^seg` definitions (`target: Component AP50^seg > 25.2%, Severity AP50^seg > 30.9%`).
- [ ] **Step 4: Run unit tests locally & save `evaluation/multiview/phase_b_cddm_benchmark.json`.**

---

### Task 6: Stage 3 Pixel-Level Panel Segmentation Upgrade on `CarDD` (`S(i,k)` Overlap)

**Files:**
- Create: `src/component/panel_segmenter.py`
- Modify: `src/component/identifier.py` (add `assign_panels_by_mask_overlap(damage_mask, panel_masks, min_overlap=0.15)`)
- Test: `tests/test_panel_mask_overlap.py`

**Interfaces:**
- Produces `assign_panels_by_mask_overlap(damage_mask: np.ndarray, panel_masks: Dict[str, np.ndarray], min_overlap: float = 0.15) -> List[Dict[str, float]]`

- [ ] **Step 1: Write failing tests** in `tests/test_panel_mask_overlap.py` verifying:
  - A diagonal scratch mask overlapping `60%` `door` and `40%` `quarter_panel` returns **both** panels sorted by overlap score $S(i,k) = \frac{|M_i \cap P_k|}{|M_i|}$.
  - Tiny `<5%` stray overlap noise is filtered out cleanly.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_panel_mask_overlap.py -v` -> FAIL.
- [ ] **Step 3: Train `YOLO26s-seg` / `SegFormer-B0` panel parser** on `CDDM` 9 exterior components (+ mapped `roof` / `glass` / `wheel_tire` annotations or `500–1,000` annotated CarDD train/val part masks) on Colab.
- [ ] **Step 4: Evaluate on the frozen 150 CarDD test boxes** (`component_human_validation_150.csv`) comparing Phase A heuristic (`87.33%`, `front_bumper 0.4545`, `rear_bumper 0.5714`) vs. **Panel Segmentation `S(i,k)`** (`target ≥ 92–95%` accuracy, `front/rear_bumper F1 ≥ 0.80+`).

---

### Task 7: Stage 4 Severity Upgrade (`ConvNeXt-Small` / `Swin-Tiny` CORAL + Multimodal Mask Fusion)

**Files:**
- Modify: `src/severity/ordinal.py` (add `convnext_small`, `swin_t`, `efficientnet_v2_s` backbones + optional tabular mask/panel scalar fusion branch `MultimodalCoralSeverity`)
- Modify: `src/severity/train_severity.py` (support `384px` input, `RandAugment`, multi-seed evaluation)
- Test: `tests/test_multimodal_coral.py`

**Interfaces:**
- Produces `MultimodalCoralSeverity(backbone_name="convnext_small", tabular_dim=5, num_classes=3)`

- [ ] **Step 1: Write failing tests** in `tests/test_multimodal_coral.py` verifying:
  - `convnext_small` and `swin_t` instantiate inside `CoralSeverityClassifier` (`(2, 2)` logits, valid `(2, 3)` simplex).
  - `MultimodalCoralSeverity` fuses image tensor `(B, 3, 384, 384)` with normalized mask/panel features `(B, 5)` cleanly.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_multimodal_coral.py -v` -> FAIL.
- [ ] **Step 3: Train on Colab GPU** on exact frozen `data3a` split (`1,141 / 245 / 245`) across `3` seeds (`42, 123, 2026`):
  1. `ConvNeXt-Small CORAL` (`384px`)
  2. `Swin-Tiny CORAL` (`224/384px`)
  3. **Multimodal CORAL** (image + Stage-1/3 mask area, damage count, max panel criticality) + ensemble check on `val`
- [ ] **Step 4: Evaluate once on `data3a` test (`N=245`)**, targeting Accuracy **`≥ 78–82%`** (up from Phase A `70.61%` and Base `62.04%`), QWK **`≥ 0.80`**, Extreme Error **`< 1.5%`**, saving `evaluation/severity/phase_b_ordinal_benchmark.json`.

---

### Task 8: Full Cross-Domain Evaluation & Adaptation on `VeHIDE` (`2,324` Val Images)

**Files:**
- Modify: `src/experiments/generalization_eval.py` (full `2,324`-image evaluation using `pycocotools` COCO `AP` + clean exclusion of `mat_bo_phan`)
- Create: `src/detection/train_domain_adapted.py` (`CarDD + VeHIDE` multi-source training)
- Test: `tests/test_vehide_mapping.py`

- [ ] **Step 1: Write failing test** in `tests/test_vehide_mapping.py` asserting exact 1-to-1 class-ID mapping between `instances_vehide_val.json` and `CarDD` 6 classes (`mat_bo_phan` excluded cleanly without silently inflating FP/FN).
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_vehide_mapping.py -v` -> FAIL.
- [ ] **Step 3: Execute on Colab GPU** comparing on **all `2,324` VeHIDE validation images**:
  1. Phase A baseline `YOLOv8n` zero-shot (real COCO `AP50` & `AP`)
  2. Phase B `YOLO26-seg-P2` (`CarDD`-only zero-shot)
  3. Phase B `CarDD + VeHIDE` harmonized multi-domain model (verifying no degradation on `CarDD` test while maximizing `VeHIDE` `AP50`/`AP`).
- [ ] **Step 4: Save `evaluation/generalization/phase_b_vehide_full_eval.json`.**

---

### Task 9: Catalog Completion & Real Workshop Paired Invoice Validation (Decision Gate)

**Files:**
- Modify: `src/cost/part_catalog_estimator.py` (direct `roof` & `quarter_panel` pricing rows + multi-panel paint-blend discount rule)
- Create: `src/cost/residual_pricing.py` (Catalog + Learned `CatBoost` Visual Residual + Split CQR)
- Test: `tests/test_residual_pricing.py`

**Interfaces:**
- Produces `ResidualCatalogPricer.fit(X_vis_meta, catalog_base_inr, y_invoice_inr)` & `.predict_with_cqr(...)` enforcing `predicted_cost >= 0`.

- [ ] **Step 1: Write failing tests** in `tests/test_residual_pricing.py` testing:
  - Non-negativity (`lower >= 0`, `point >= 0`), monotonic intervals, and improved MAE over `catalog_base_inr` on a synthetic residual dataset.
- [ ] **Step 2: Run tests to verify failure:** `pytest tests/test_residual_pricing.py -v` -> FAIL.
- [ ] **Step 3: Audit & expand `data/processed/cardekho_part_prices_inr.csv`** with direct `roof` and `quarter_panel` OEM rows (eliminating ontology-scaling guesses).
- [ ] **Step 4: Paired Data Decision Gate:**
  - **If 100–500 paired workshop pre-repair photos + itemized bills are collected:** group by vehicle/repair event, run Stage 1–4 visual extraction on Colab/local, benchmark `Metadata-only` vs `Catalog-only` vs `Catalog + CatBoost Visual Residual` + `Split CQR` (comparing directly against `Kulkarni et al. 2024` `5–50%` heuristic).
  - **If paired workshop invoices are not yet ready:** retain Copart (`CatBoost + Split CQR 90.17%`) and verified CarDekho INR catalog as separate validated branches in the paper without overclaiming invoice MAE.

---

### Task 10: Multi-Seed Statistical Verification, Latency/FLOPs Pareto Table & Reputed-Venue Paper Rewrite

**Files:**
- Create: `src/experiments/compile_benchmark_tables.py` (reads saved JSON artifacts and generates verified LaTeX table macros — zero manual transcription)
- Modify: `research/conference_manuscript.tex` (or create `research/tits_or_wacv_manuscript.tex` matching the exact chosen venue template)
- Test: `pytest tests -q`

- [ ] **Step 1:** Run 3-seed verification (`42, 123, 2026`) on winning Phase B configurations (`CarDD`, `CDDM`, `data3a`, `Copart`) and compute `mean ± SD` + paired bootstrap 95% CIs + `Params (M)`, `GFLOPs`, and `FPS` vs `CarDD` (`DCN+` `ResNet-101`) and `MVA-CDD` (`SOLOv2`).
- [ ] **Step 2:** Generate qualitative Grad-CAM, damage/panel mask overlays, and failure-case grids directly from test predictions (no web/stock photos).
- [ ] **Step 3:** Generate LaTeX comparison tables automatically via `compile_benchmark_tables.py` and verify every citation, DOI, license statement, and word count for the target reputed venue.
- [ ] **Step 4:** Run full test suite (`pytest tests -v`) confirming 100% pass rate before Overleaf PDF compilation and submission.

---

## Execution Order & Estimated Colab GPU Budget

| Order | Task | Recommended Colab GPU | Approx. Runtime |
|---|---|---|---|
| 1 | Task 1 (Scripts + Colab Notebook + Dataset Prep) | Local + Colab T4/CPU | 1–2 hrs setup |
| 2 | Tasks 2–3 (`CarDD` `-seg-P2` + `RT-DETR` + SAHI/WBF + `500` clean test) | **Colab L4 (24GB) or A100 (40GB)** | 3–5 hrs GPU |
| 3 | Task 4 (Stage 2 7-class `background_fp` verifier on predicted crops) | Colab T4 / L4 | 45 min GPU |
| 4 | Tasks 5–6 (`CDDM` multi-view benchmark + pixel panel segmentation) | **Colab L4 / A100** | 3–4 hrs GPU |
| 5 | Task 7 (`ConvNeXt-Small / Swin-T` CORAL 3-seed on `data3a`) | Colab T4 / L4 | 1 hr GPU |
| 6 | Task 8 (Full `2,324` `VeHIDE` COCO AP + `CarDD+VeHIDE` adaptation) | Colab L4 / A100 | 2–3 hrs GPU |
| 7 | Tasks 9–10 (Catalog/Paired validation + multi-seed tables + paper rewrite) | Local + Colab | 2–3 hrs |

---

## Next Step (Plan Review Gate)

**Plan complete and saved to `docs/superpowers/plans/2026-12-20-cloud-gpu-phase-b-upgrade-plan.md`. Please review the plan. Which execution approach would you prefer?**

- **Subagent-driven** - Dispatch focused subagents per task locally (building the dataset converters, `pycocotools` evaluator, SAHI/WBF wrapper, CORAL multimodal extension, and Colab notebook) with independent review per task before you run the GPU cells on Colab.
- **Native** - I implement the local scripts, tests, and `notebooks/colab_cloud_training.ipynb` directly in this session, verify all tests pass locally, and then hand you the ready-to-run Colab notebook + sync workflow to run on your Google Colab GPU.

For this plan I recommend **Native** execution for building the local scripts, unit tests, and Colab notebook first (followed by running the notebook on your Colab L4/A100 GPU and syncing the output JSONs/weights back), because all scripts are tightly coupled through shared COCO/YOLO evaluation schemas and cannot run the heavy `1024px` GPU trainings locally anyway. Does the plan capture what you want, and which approach should we use?
