# Unified Phase B Cloud-GPU Execution Plan (Maximum Accuracy & Reputed-Venue Rigor)

> **Synthesizes:** [PHASE_B_CLOUD_GPU_PUBLICATION_PLAN.md](file:///c:/Users/ASUS/OneDrive/Desktop/Antigravity/Capstone%20Project/car-damage-ai/PHASE_B_CLOUD_GPU_PUBLICATION_PLAN.md) (scientific protocol, clean-car & CDDM gates, paired-invoice rigor) + [2026-12-20-cloud-gpu-phase-b-upgrade-plan.md](file:///c:/Users/ASUS/OneDrive/Desktop/Antigravity/Capstone%20Project/car-damage-ai/docs/superpowers/plans/2026-12-20-cloud-gpu-phase-b-upgrade-plan.md) (high-res `YOLO26/11-seg-P2` + `RT-DETR`, SAHI+WBF, 4-ch edge verifier, `384px` `ConvNeXt-Small/Swin-T` CORAL, full `VeHIDE` COCO AP).

**Goal:** Build and unit-test the complete local Phase B infrastructure, model configurations, evaluators, and Colab notebook so Google Colab (L4 24GB / A100 40GB) runs yield maximum defensible vision, multi-view, severity, and cost accuracy without test-set leakage or invalid comparisons.

**Tech Stack:** PyTorch 2.4+, Ultralytics 8.4+ (`yolo26-seg-p2`, `yolo11-seg-p2`, `yolo26m-seg`, `rtdetr-l`), `torchvision` (`convnext_small`, `swin_t`, `efficientnet_v2_s`), `pycocotools`, `sahi`, `ensemble-boxes` (WBF), `albumentations`, `imagehash`, `catboost`, `shap`.

## Non-Negotiable Scientific & Accuracy Rules (Merged Best Choices)

1. **Zero Test-Set Tuning:** Select model architecture, resolution (`640/960/1024`), SAHI overlap, WBF weights, and confidence thresholds strictly on `val` splits; run `test` once per frozen model.
2. **Preserve Group Boundaries:** Disjoint `car_id` for `CDDM`, original `2,816/810/374` splits + perceptual-hash duplicate audit for `CarDD`, and event-grouped splits for any workshop invoices.
3. **Segmentation-First + Stride-4 P2 + Specular Hard-Negatives:** Restore original `CarDD` polygon masks (not boxes alone), pair `1024px` resolution with a custom stride-4 `P2` head (`-seg-p2`) for thin cracks (`AP = 13.62` baseline), and train with `albumentations` glare/blur + clean undamaged vehicle hard-negatives.
4. **Separate Single-Model vs. SAHI/WBF Headline Tables:** Report both single-model (`Params`, `GFLOPs`, `FPS`) and `SAHI+WBF` accuracy/latency cleanly so comparisons with `CarDD` (`DCN+`) and `CDDM` (`MVA-CDD`) stay fair.
5. **Kill-Switch on Stage 2:** Retire `EfficientNet-B0` unless the upgraded 7-class (`6 damage + background_fp`) 4-channel RGB+Sobel verifier strictly improves E2E F1 and clean-car precision on `val`.
6. **Semantic Task Separation:** Keep `CDDM` morphology (`scratches/dents/cracks`) + `9` components strictly distinct from `data3a` ordinal severity (`minor/moderate/severe`) and `Copart` salvage (`USD`) vs workshop invoices (`INR`).
7. **Colab ↔ Drive Durability:** Copy datasets to Colab local SSD (`/content/datasets/`) for training speed; stream checkpoints, manifests (`SHA256`), `nvidia-smi`, and `pycocotools` JSON outputs to `Drive/VehicleDamagePhaseB/`.

---

## Local Build & Verification Tasks (Executable Right Now via TDD)

### Task B1: CarDD Polygon-to-YOLO-Seg Converter, CDDM Splitter & Manifest/Duplicate Auditor
- **Files:** `src/utils/prepare_cardd_seg.py`, `src/utils/prepare_cddm.py`, `src/utils/dataset_manifest.py`, `tests/test_dataset_converters.py`
- **Features:** Reversible image-ID mapping, polygon rasterization IoU sanity verification, degenerate polygon filtering, perceptual hash (`imagehash.phash`) cross-split duplicate audit, and disjoint `car_id` enforcement on `CDDM`.

### Task B2: Official `pycocotools` Box & Mask Evaluator + Clean-Car Negative Benchmark
- **Files:** `src/detection/evaluate_coco_ap.py`, `tests/test_coco_evaluator.py`
- **Features:** Exact `AP`, `AP50`, `AP75`, `AP_S`, `AP_M`, `AP_L`, per-class AP (`bbox` & `segm`), image-level bootstrap 95% CIs, and `CarDD` Section V-G clean-car `FP/image` & `specificity`.

### Task B3: Custom High-Res `YOLO11-seg-P2` / `YOLO26-seg-P2` Configs, Cloud Trainer & SAHI+WBF Inference
- **Files:** `configs/phase_b/yolo11_seg_p2.yaml`, `configs/phase_b/yolo26_seg_p2.yaml`, `src/detection/train_cloud_detector.py`, `src/detection/sahi_wbf_infer.py`, `tests/test_cloud_detector_configs.py`, `tests/test_sahi_wbf.py`
- **Features:** Verify custom `-seg-p2` YAMLs load cleanly in Ultralytics `8.4+`, `albumentations` glare/motion-blur pipeline, and `val`-tunable SAHI + WBF inference with latency accounting.

### Task B4: Stage 2 7-Class Predicted-Box & Sobel-Edge Background Verifier
- **Files:** `src/classification/train_fp_verifier.py`, `tests/test_fp_verifier.py`
- **Features:** Extracts Stage-1 predicted crops (`IoU >= 0.50` → damage class; `IoU < 0.15` → `background_fp`), 4-channel RGB+Sobel crop tensor builder, and E2E `val` precision/F1 gate.

### Task B5: `CDDM` Multi-View Homography/Score Fusion & Pixel Panel Overlap `S(i,k)`
- **Files:** `src/multiview/cddm_fusion.py`, `src/component/identifier.py`, `tests/test_cddm_alignment.py`, `tests/test_panel_mask_overlap.py`
- **Features:** Confidence-gated cross-view homography alignment with non-warped score-fusion fallback + alignment-failure logging; pixel overlap $S(i,k) = \frac{|M_i \cap P_k|}{|M_i|}$ supporting multi-panel scratch/dent billing.

### Task B6: `384px` `ConvNeXt-Small` / `Swin-Tiny` CORAL & Multimodal Mask-Area Severity
- **Files:** `src/severity/ordinal.py`, `src/severity/train_severity.py`, `tests/test_multimodal_coral.py`
- **Features:** Adds `convnext_small`, `swin_t`, `efficientnet_v2_s` + `MultimodalCoralSeverity` (fusing `RGB` with `5` frozen predicted mask/panel features) + `384px` training resolution & `RandAugment`.

### Task B7: Full `VeHIDE` COCO Evaluator, `ResidualCatalogPricer`, Pinned Colab Env & Master Notebook
- **Files:** `src/experiments/generalization_eval.py`, `src/cost/residual_pricing.py`, `requirements-colab.txt`, `notebooks/phase_b_colab_master.ipynb`, `tests/test_vehide_mapping.py`, `tests/test_residual_pricing.py`
- **Features:** Full `2,324`-image `VeHIDE` `pycocotools` evaluation (`mat_bo_phan` excluded), `ResidualCatalogPricer` (`catalog + CatBoost visual residual + Split CQR` for paired workshop data), and turnkey Colab L4/A100 notebook split into Session 0 (Setup/A0) through Workstreams A–D.
