# Project Session Log: 05chat — Phase B Cloud-GPU Architecture, Colab Pipeline & Severity Breakthrough

**Project:** AI-Based Car Damage Detection and Repair Cost Estimation (`Damage2Cost`)  
**Date:** 2026-12-21  
**Status:** Full Phase B Cloud-GPU codebase & Colab master notebook built and verified locally (**53 passed** in `pytest tests -v`), synced to `origin/main`, and initial Colab GPU severity runs (`0273450`) completed (`78.37%` Accuracy / `0.8238` QWK on `data3a`).

---

## 1. Unified Phase B Planning & Base Paper Benchmarks

1. **Synthesized Cloud-GPU Publication Plan (`docs/superpowers/plans/2026-12-21-phase-b-unified-cloud-plan.md`):**
   - Audited and merged [2026-12-20-cloud-gpu-phase-b-upgrade-plan.md](docs/superpowers/plans/2026-12-20-cloud-gpu-phase-b-upgrade-plan.md) and [PHASE_B_CLOUD_GPU_PUBLICATION_PLAN.md](PHASE_B_CLOUD_GPU_PUBLICATION_PLAN.md).
   - Verified base paper benchmark targets in `Capstone/`:
     - **CarDD (`Wang et al. 2023`, `DCN+`):** Box `AP50 78.8` / `AP 60.6` / `AP_S 37.1`; Mask `AP50 77.7` / `AP 57.0`; undamaged clean-car test protocol (`374` damaged + `500` clean).
     - **CDDM (`Peng et al. 2025`, `MVA-CDD`):** `3,107` train / `632` val / `675` test distant+close-up pairs; `25.2% AP50^seg` (components), `30.9% AP50^seg` (scratches/dents/cracks).
     - **Kulkarni et al. (2024):** CarDekho used-car `AdaBoost` `R² = 0.9271` with heuristic `5%–50%` damage discounts.
   - Enforced strict anti-leakage rules (`val`-only threshold tuning, group-disjoint splits by `car_id`/`vehicle_id`, SHA-256 + pHash deduplication, single-model vs ensemble separation, Stage-2 kill-switch, and full `2,324`-image VeHIDE protocol).

---

## 2. Phase B Modules Built & Verified (53 Passed Locally)

1. **Dataset Prep, Integrity & Official COCO Evaluator:**
   - `src/utils/prepare_cardd_seg.py`: CarDD COCO polygon-to-YOLO-seg converter with rasterized IoU quality gate.
   - `src/utils/prepare_cddm.py`: Strict `car_id`-disjoint split builder for CDDM pairs.
   - `src/utils/dataset_manifest.py`: SHA-256 exact and perceptual pHash near-duplicate detector across splits.
   - `src/detection/evaluate_coco_ap.py`: Official `pycocotools` Box & Mask AP (`AP`, `AP50`, `AP75`, `AP_S`, `AP_M`, `AP_L`, per-class AP) and clean-car negative specificity evaluator.

2. **Cloud Segmentation Models & SAHI+WBF Inference:**
   - Custom P2/4 high-resolution micro-defect configs: `configs/phase_b/yolo26_seg_p2.yaml` (`Segment26`) and `configs/phase_b/yolo11_seg_p2.yaml` (`Segment`).
   - `src/detection/train_cloud_detector.py`: Scale-resolving trainer (`yolo26-seg-p2`, `yolo11-seg-p2`, `rtdetr-l`), Albumentations glare/blur/flip augmentations, and COCO prediction JSON exporter.
   - `src/detection/sahi_wbf_infer.py`: Overlapping tile slicing + `ensemble-boxes` Weighted Boxes Fusion.

3. **Stage-2 Kill-Switch Verifier, Multi-View Fusion & Pixel Panel Overlap:**
   - `src/classification/train_fp_verifier.py`: 7-class (`6 damage + background_fp`) 4-channel RGB+Sobel `SobelFPVerifier` and `compare_detector_vs_verified_e2e` E2E gate.
   - `src/multiview/cddm_fusion.py`: ORB+RANSAC view homography estimation with determinant/inlier gating and non-warped score-fusion fallback.
   - `src/component/panel_segmenter.py` & `src/component/identifier.py`: Pixel damage-to-panel overlap $S(i, k)$ (`assign_panels_by_mask_overlap`) supporting multi-panel paint blending with spatial-affinity fallback.

4. **Severity Upgrades, Full VeHIDE COCO & Residual Pricing:**
   - `src/severity/ordinal.py`, `src/severity/dataset.py`, `src/severity/train_severity.py`, `src/severity/evaluate_severity.py`: Added `convnext_small`, `swin_t`, `efficientnet_v2_s`, `MultimodalCoralSeverity`, `384px` gentle `RandAugment`, differential backbone LR (`--backbone-lr-mult`), 3-epoch linear warmup + cosine decay, gradient clipping (`max_norm=1.0`), Windows-to-Linux backslash normalization, and balanced `0.5 * QWK + 0.5 * Macro-F1` checkpoint selection.
   - `src/severity/eval_ensemble.py`: Horizontal-flip TTA + validation-tuned probability blending (NLL tie-broken) for severity checkpoints.
   - `src/experiments/generalization_eval.py`: Added `evaluate_vehide_coco` supporting all `2,324` VeHIDE validation images while excluding `mat_bo_phan` and reporting absent `tire flat`.
   - `src/cost/residual_pricing.py`: `ResidualCatalogPricer` combining deterministic catalog/paint/labour pricing with CatBoost log-residual regression, Split Conformal intervals, and leakage-checked `GroupKFold` CV.
   - `requirements-colab.txt`, `scripts/build_phase_b_colab_notebook.py`, and `notebooks/phase_b_colab_master.ipynb` (10-cell turnkey Colab notebook with GPU check, Git LFS media fallback, VRAM batch scaling, and Drive reporting).

---

## 3. Colab Cloud GPU Runs So Far (`Tesla T4`, `14.56 GB VRAM`)

- **Session 0 (`Cell 1`):** Verified `torch 2.14.1+cu130`, `cuda_available: true`, `ultralytics 8.4.250`, and Git LFS checkpoint pulls cleanly.
- **Workstream B2 (`data3a`, `test n = 245`):**
  1. Initial naive `lr=0.0003` run (`72bc423`) overfit (`ConvNeXt-Small`: `67.35%` Acc / `0.7234` QWK; `Swin-T`: `57.55%` Acc / `0.5860` QWK).
  2. Tuned differential LR + warmup + grad clipping + composite selector run (`0273450`) delivered large gains over Phase A (`ResNet-18 @ 224px`: `70.61%` Acc / `0.7045` Macro-F1 / `0.7354` QWK):
     - **`ConvNeXt-Small @ 384px`:** **`78.37%` Acc** (`+7.76 pp`), **`0.7811` Macro-F1**, **`0.8238` QWK**, `0.2245` MAE, `0.82%` extreme error (`minor F1 = 0.8466`, `moderate F1 = 0.6710`, `severe F1 = 0.8256`).
     - **`EfficientNetV2-S @ 384px`:** **`77.14%` Acc** (`+6.53 pp`), **`0.7713` Macro-F1**, **`0.8196` QWK**, `0.2327` MAE, **`0.41%` extreme error**.
     - **`Swin-T @ 384px`:** `68.57%` Acc, `0.6559` Macro-F1, `0.7729` QWK, `0.82%` extreme error.
  3. All 3 trained severity checkpoints are saved in Google Drive (`MyDrive/VehicleDamagePhaseB/checkpoints/severity_*_384_tuned/best_ordinal_model.pt`) — **no severity re-training needed tomorrow.**
- **CLI Fix Pushed (`f0f02ad`):** Fixed `ModuleNotFoundError: No module named 'src'` in `src/severity/eval_ensemble.py` (and other Phase B CLI scripts) and added **Workstream B2-Fast (~15s)** cell to evaluate the saved checkpoints with TTA + val-tuned blending without re-training.
- **Local Verification (`f0f02ad`):** `pytest tests -v` -> **53 passed, 0 failed, 0 skipped**.

---

## 4. Agenda to Continue Tomorrow

1. **Quick Severity Ensemble (~15s, no retrain):** Open `notebooks/phase_b_colab_master.ipynb` (`f0f02ad`) in Colab -> run **Cell 1 (`Session 0`)** + **Workstream B2-Fast** cell to record TTA + 3-model ensemble test metrics (`ConvNeXt-Small + EfficientNetV2-S + Swin-T`).
2. **Download & Mount Vision Datasets in Google Drive (`MyDrive/VehicleDamagePhaseB/datasets/`):**
   - `CarDD_release` (`4,000` images + COCO polygons + `500` clean-car negatives from https://cardd-ustc.github.io/ licensing form, or Hugging Face/Kaggle mirrors noted earlier).
   - `VehiDE` raw images (from Kaggle `hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection`) matching repo `data/annotations/instances_vehide_val.json`.
   - `CDDM` (`https://github.com/SCUT-CCNL/CDDM`) once approved.
3. **Run Workstream A & B1 on Colab L4/A100 GPU:** Train `YOLO26m-seg-P2`, `YOLO11m-seg-P2`, `RT-DETR-L` (`1024px`), score single models + `SAHI+WBF` via official COCO Box/Mask AP (`evaluate_coco_ap.py`), run 7-class `SobelFPVerifier` kill-switch gate, and run full `2,324`-image `VeHIDE` evaluation.
4. **Integrate All Verified Phase B Cloud Results into the Paper & Tests:** Export all saved JSON/CSV tables into `research/conference_manuscript.tex` (with base-paper comparison tables) and compile final PDF.
