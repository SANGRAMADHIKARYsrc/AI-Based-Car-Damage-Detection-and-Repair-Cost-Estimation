# Project Session Log: 06chat — Kaggle T4 x2 Completion, Final Accuracy Audit & Pipeline Release

**Project:** AI-Based Car Damage Detection and Repair Cost Estimation (`Damage2Cost`)  
**Date:** 2026-12-23  
**Base Commit Pushed:** `0b25e45` (`origin/main`)  
**Verification:** `66 passed, 10 warnings in 92.63s` (`pytest tests -v`), Git LFS verified (`3/3` final Phase B `.pt` checkpoints pushed cleanly).

---

## 1. Kaggle `GPU T4 x2` Integration & Repository State (`0b25e45`)

1. **Kaggle Run (`notebook4ce927c570` on `2x Tesla T4 14.56 GB`, `f48b464`):**
   - Trained all three detection/segmentation architectures to completion (`run_status.json`: `"status": "trained_complete"`):
     - `yolo26s_seg_p2v2_1024`: `65/65` epochs (`8,749.29 s`)
     - `yolo11s_seg_p2v2_1024`: `65/65` epochs (`7,110.73 s`)
     - `rtdetr_l_800`: `50/50` epochs (`7,642.51 s`)
   - Synced lightweight Kaggle outputs into `evaluation/phase_b_reports/` and promoted only final `best.pt`, `results.csv`, `args.yaml`, and summary plots into `models/detection/phase_b_*` (tracked via Git LFS: `22.67 MB + 19.93 MB + 63.21 MB`).
   - Updated `.gitignore` to exclude the raw `3.4 GB` `VehicleDamagePhaseB/` folder and large `*_preds.json` dumps (such as `114.18 MB` `vehide_yolo26s_seg_p2v2_1024_preds.json`) while keeping compact metric summaries tracked.

2. **Production Pipeline Upgrade (`src/pipeline/damage_pipeline.py`):**
   - Switched default `detector_weights` in `CarDamageAIPipeline` from `phase4_yolov8n_baseline` to `models/detection/phase_b_yolo26s_seg_p2v2_1024/weights/best.pt` (with automatic fallback preserved, keeping Phase 4 baseline checkpoints intact).
   - Replaced inflated bounding-box area with segmentation-mask pixel area (`mask_area_ratio`, `area_source = "segmentation_mask"`) for instance Damage Severity Index (DSI) and cost estimation, rendered semi-transparent mask overlays, and disabled the legacy Stage-2 crop override by default (`use_stage2_classifier = False`).
   - Fixed PIL RGB handling inside `build_ultralytics_predict_fn` (`src/detection/sahi_wbf_infer.py`).
   - Updated `evaluation/phase_b/compiled_tables.tex`, `evaluation/phase_b/compiled_summary.json`, and `research/conference_manuscript.tex` (`tab:base_vs_upgrade`, `tab:phaseb_cardd_coco`, Abstract, Method, Results, Discussion, and Conclusion).

---

## 2. Final Accuracy Comparison (`Before` vs. `Now` vs. `Base Paper`)

### A. Stage 1 & 2: CarDD Test Detection & Segmentation ($N = 374$, Canonical `pycocotools`)

| Model / Variant | Params | RTX 2050 Speed | Box AP | Box $\text{AP}_{50}$ | Mask AP | Mask $\text{AP}_{50}$ | Crack $\text{AP}_{50}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CarDD Base Paper (`Wang et al. 2023 DCN+ R101`)** | — | — | `0.6060` | `0.7880` | `0.5700` | `0.7770` | `0.2960` (AP) |
| **Phase A Baseline (`YOLOv8n` @ $640$)** | $3.01\,\text{M}$ | $26.13\,\text{ms}$ ($38.3\,\text{FPS}$) | $0.5091$ | $0.6955$ | — | — | $0.3502$ (`0.2736*`) |
| `RT-DETR-L` ($800$) | $32.82\,\text{M}$ | $96.78\,\text{ms}$ ($10.3\,\text{FPS}$) | $0.4874$ | $0.6241$ | — | — | $0.2969$ |
| `YOLO11s-seg-P2v2` ($1024$) | $10.24\,\text{M}$ | $51.89\,\text{ms}$ ($19.3\,\text{FPS}$) | $0.5575$ | $0.7313$ | $0.5161$ | $0.7000$ | $0.4084$ |
| **Upgraded Default (`YOLO26s-seg-P2v2` @ $1024$)** | **$11.61\,\text{M}$** | **$61.93\,\text{ms}$ ($16.1\,\text{FPS}$)** | **`0.5741`** | **`0.7704`** | **`0.5531`** | **`0.7614`** | **`0.5115`** (`0.2387` AP) |
| `WBF (Y26s + Y11s)` (*val*-weighted) | $21.85\,\text{M}$ | $\approx 8.8\,\text{FPS}$ | $0.5790$ | $0.7656$ | — | — | $0.4673$ |
| `WBF (Y26s + Y11s + RT-DETR)` | $54.67\,\text{M}$ | $\approx 4.7\,\text{FPS}$ | $0.4376$ | $0.5937$ | — | — | $0.4013$ |
| `SAHI + WBF (Y26s, slice 640, overlap 0.25)` | $11.61\,\text{M}$ | $219.88\,\text{ms}$ ($4.55\,\text{FPS}$) | $0.4196$ | $0.7279$ | — | — | $0.5111$ |

- **Paired Bootstrap Gains (`YOLO26s-seg-P2v2` vs. `YOLOv8n` under `pycocotools`):** **`+0.0650 AP`** ($95\%$ CI $[+0.0488, +0.0831]$) and **`+0.0749 AP50`** ($[+0.0495, +0.1008]$).
- **Per-Class Box $\text{AP}_{50}$ (`YOLOv8n` $\to$ `YOLO26s-seg-P2v2`):**
  - `dent`: `0.5747` $\to$ **`0.6557`** ($+8.10\,\text{pp}$)
  - `scratch`: `0.5418` $\to$ **`0.6593`** ($+11.75\,\text{pp}$)
  - `crack`: `0.3502` $\to$ **`0.5115`** ($+16.13\,\text{pp}$)
  - `glass shatter`: `0.9817` $\to$ **`0.9928`** ($+1.11\,\text{pp}$)
  - `lamp broken`: `0.8400` $\to$ **`0.8958`** ($+5.58\,\text{pp}$)
  - `tire flat`: `0.8847` $\to$ **`0.9075`** ($+2.28\,\text{pp}$)
- **Stage-2 E2E Kill-Switch Audit (`CarDD Test`, `conf = 0.25`, `pad = 10%`):**
  - On `YOLOv8n`: `524/785` matched ($903$ predicted); S1 E2E F1 **`0.6007`** vs. S2 `EffNet-B0` `0.5948`.
  - On `YOLO26s-seg-P2v2`: `575/785` matched ($847$ predicted); S1 matched crop accuracy **`96.70%`** vs. `EffNet-B0` `96.00%`; S1 E2E F1 **`0.6875`** (`P 0.6623 / R 0.7146`) vs. S2 **`0.6777`** (`P 0.6529 / R 0.7045`).

### B. Stages 3–5 & Cross-Domain Benchmark Summary

| Stage / Track | Before / Baseline | Current Verified Result | Status / Scope Note |
| :--- | :---: | :---: | :--- |
| **Stage 3: Component Ontology** ($N=150$ boxes) | `87.33%` Acc / `0.8477` F1 (red-car bug) | **`87.33%` Acc / `0.8477` Macro-F1 / `0.8818` W-F1** | Guarded uniform-red-body rejection prevents false `rear_bumper` flips |
| **Stage 4: Severity (`data3a`, $N=245$) — Local Disk** | CE ResNet-18 ($224$): `62.04%` Acc / `0.5951` QWK / `3.67%` ext. err. | **CORAL ResNet-18 ($224$): `70.61%` Acc / `0.7354` QWK / `2.04%` ext. err.** | $+8.57\,\text{pp}$ Acc, $+0.1403$ QWK, $-44.4\%$ extreme errors (`evaluation/severity/`) |
| **Stage 4: Severity (`data3a`, $N=245$) — Colab Run** | `62.04%` (CE) / `70.61%` (CORAL ResNet-18) | **`79.59%` Acc / `0.7878` Macro-F1 / `0.8227` QWK** | `ConvNeXt-Small @ 384px + TTA` recorded in `05chat.md`; Drive JSONs still to be pulled locally |
| **Stage 5: Cost Regression (`Copart`, $N=2{,}878$)** | `HistGBR`: $\text{MAE}=\$4{,}701.78$, $R^2=0.4528$ | **`CatBoost`: $\text{MAE}=\$4{,}664.36$, $R^2=0.4598$** (`WAPE 34.32%`) | 3-seed MAE $\$4{,}663.74 \pm \$1.31$; $95\%$ CI $[+\$3.47, +\$71.75]$ vs. `HistGBR` |
| **Stage 5: $90\%$ Uncertainty (`Copart`, $N=2{,}878$)** | Raw LightGBM quantiles: `86.62%` PICP ($\text{Winkler } \$28{,}626$) | **Split CQR (log): `90.17%` PICP ($\text{Winkler } \$28{,}412$)** | Restores nominal $\ge 90\%$ finite-sample coverage (`abstain_rate 10.18%`) |
| **Indian OEM Pricing Engine** | — | **`2,525`-part CarDekho INR catalog** (`18%` GST + $20\%$ multi-panel blend discount) | Deterministic verified lookup |
| **Cross-Domain VeHIDE Zero-Shot (`COCOeval`)** | `250`-img proxy (`F1 0.2724`) | **Full `2,324` imgs: `AP = 0.0973`, `AP50 = 0.1851`** | `5,587` mapped anns (`448` `mat_bo_phan` excluded; `tire flat` absent) |

---

## 3. Direct Accuracy Difference vs. Base Papers (`Capstone/`)

### A. CarDD Detection & Segmentation ($N = 374$) vs. `Wang et al. (2023)` Table IV & V

Comparing our single-stage **`YOLO26s-seg-P2v2` ($1024^2$, $11.61\,\text{M}$ params, $16.1\,\text{FPS}$: `76.14%` Mask $\text{AP}_{50}$, `77.04%` Box $\text{AP}_{50}$, `55.31%` Mask $\text{AP}$, `57.41%` Box $\text{AP}$)** directly against the architectures reported in `CarDD_A_New_Dataset_for_Vision-Based_Car_Damage_Detection - Copy.pdf`:

| Base Paper Model | Mask $\text{AP}_{50}$ | Box $\text{AP}_{50}$ | Mask $\text{AP}$ | Box $\text{AP}$ | Difference (Ours Minus Base Paper) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`YOLO26s-seg-P2v2` (Ours Now)** | **`76.14%`** | **`77.04%`** | **`55.31%`** | **`57.41%`** | — |
| `Mask R-CNN` (`ResNet-50`) | `65.5%` | `66.3%` | `48.4%` | `49.2%` | **`+10.64%` / `+10.74%` $\text{AP}_{50}$**, **`+6.91%` / `+8.21%` $\text{AP}$** |
| `Mask R-CNN` (`ResNet-101`) | `66.0%` | `67.7%` | `49.4%` | `51.1%` | **`+10.14%` / `+9.34%` $\text{AP}_{50}$**, **`+5.91%` / `+6.31%` $\text{AP}$** |
| `CM-R-CNN` (`ResNet-101`) | `63.9%` | `65.4%` | `49.2%` | `52.0%` | **`+12.24%` / `+11.64%` $\text{AP}_{50}$**, **`+6.11%` / `+5.41%` $\text{AP}$** |
| `GCNet` (`ResNet-101`) | `67.6%` | `69.3%` | `50.9%` | `52.6%` | **`+8.54%` / `+7.74%` $\text{AP}_{50}$**, **`+4.41%` / `+4.81%` $\text{AP}$** |
| `HTC` (`ResNet-101`) | `65.8%` | `68.4%` | `50.9%` | `53.4%` | **`+10.34%` / `+8.64%` $\text{AP}_{50}$**, **`+4.41%` / `+4.01%` $\text{AP}$** |
| `DCN` (`ResNet-101`) | `68.7%` | `69.8%` | `52.5%` | `54.3%` | **`+7.44%` / `+7.24%` $\text{AP}_{50}$**, **`+2.81%` / `+3.11%` $\text{AP}$** |
| `DCN+` (`ResNet-50`) | `75.7%` | `77.4%` | `55.6%` | `58.8%` | **`+0.44%` Mask $\text{AP}_{50}$**, `-0.36%` Box $\text{AP}_{50}$, `-0.29%` / `-1.39%` $\text{AP}$ |
| `DCN+` (`ResNet-101`) *(Top Model)* | **`77.7%`** | **`78.8%`** | **`57.0%`** | **`60.6%`** | `-1.56%` Mask $\text{AP}_{50}$, `-1.76%` Box $\text{AP}_{50}$, `-1.69%` / `-3.19%` $\text{AP}$ |

#### Per-Class Difference vs. Top Base Model (`DCN+ ResNet-101`, Table V: `Mask AP / Box AP`)
- **Classes Where Ours Beats `DCN+ (ResNet-101)`:**
  - `crack`: **`17.02%` vs. `16.6%` Mask AP (`+0.42 pp`)**; Box AP `23.87%` vs. `29.6%` (`-5.73 pp`)
  - `glass shatter`: **`90.59% / 90.77%` vs. `89.6% / 90.1%`** (**`+0.99 pp` Mask / `+0.67 pp` Box**)
  - `lamp broken`: **`73.44% / 71.78%` vs. `70.8% / 69.5%`** (**`+2.64 pp` Mask / `+2.28 pp` Box**)
- **Classes Where `DCN+ (ResNet-101)` Leads:**
  - `tire flat`: `87.67% / 85.50%` vs. `90.0% / 90.2%` (`-2.33 pp` Mask / `-4.70 pp` Box)
  - `scratch`: `28.83% / 35.80%` vs. `34.3% / 42.3%` (`-5.47 pp` Mask / `-6.50 pp` Box)
  - `dent`: `34.29% / 36.74%` vs. `40.5% / 42.2%` (`-6.21 pp` Mask / `-5.46 pp` Box)

### B. Other `Capstone/` Base Papers (Different Tasks / Metrics)

- **`Ma et al. (2024)` (Ford/Stanford, `DeepLabV3+`):** Evaluates closed OE fleet pixel `mIoU` (`0.804` parts / `0.463` damage `mIoU`; `0.611 / 0.392` on OEM test) without ordinal severity grading or repair pricing; ours adds `data3a` ordinal severity (`70.61%` CORAL on disk / `79.59%` Colab `ConvNeXt-Small@384+TTA`), `87.33%` 10-panel localization, and monetary estimation.
- **`Peng et al. (2025)` (`CDDM` / `MVA-CDD`):** Evaluates multi-view `CDDM` mask metrics (`30.9%` severity $\text{AP}_{50}^{\text{seg}}$, `25.2%` component $\text{AP}_{50}^{\text{seg}}$; no monetary pricing); `src/multiview/cddm_fusion.py` is implemented and ready pending `CDDM` cloud run.
- **`Kulkarni et al. (2024)` (CarDekho Resale):** Reports `AdaBoost` `R² = 0.9271` (`MAPE = 16.96%`) on **used-car resale valuation** with fixed `5%–50%` penalties and omits `YOLOv5` detection AP and confidence intervals; our pipeline predicts **actual salvage/repair loss** (`CatBoost` `MAE $4,664.36`, `R² = 0.4598`) with **`90.17%` Split CQR empirical coverage** plus a `2,525`-part Indian OEM catalog.
- **`Sahu et al. (2024)` (BE-VIP EV Insurance):** Evaluates Ethereum/IPFS smart-contract gas/latency and driving behavior scoring with `YOLOv8` accident evidence storage rather than damage AP or repair-cost accuracy.

---

## 4. Pending Optional Follow-Ups

1. Copy `MyDrive/VehicleDamagePhaseB/reports/*.json` into `evaluation/phase_b_reports/` and run `python src/experiments/compile_benchmark_tables.py` so the Colab `ConvNeXt-Small @ 384px + TTA` (`79.59%` `data3a` severity) metrics populate `compiled_tables.tex` and `research/conference_manuscript.tex`.
2. Compile `research/conference_manuscript.tex` via Overleaf or local `pdflatex` to produce the camera-ready PDF.
3. Optional post-conference extensions: Workstream A4 harmonized `CarDD + VeHIDE` training, background-aware `SobelFPVerifier` E2E validation, licensed `CDDM` multi-view benchmark, and workshop paired photo-invoice collection.
