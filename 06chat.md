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

## 3. Pending Optional Follow-Ups

1. Copy `MyDrive/VehicleDamagePhaseB/reports/*.json` into `evaluation/phase_b_reports/` and run `python src/experiments/compile_benchmark_tables.py` so the Colab `ConvNeXt-Small @ 384px + TTA` (`79.59%` `data3a` severity) metrics populate `compiled_tables.tex` and `research/conference_manuscript.tex`.
2. Compile `research/conference_manuscript.tex` via Overleaf or local `pdflatex` to produce the camera-ready PDF.
3. Optional post-conference extensions: Workstream A4 harmonized `CarDD + VeHIDE` training, background-aware `SobelFPVerifier` E2E validation, licensed `CDDM` multi-view benchmark, and workshop paired photo-invoice collection.
