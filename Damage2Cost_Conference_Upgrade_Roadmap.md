# Damage2Cost: Conference Paper Upgrade Roadmap

**Authors:** Sangram Adhikary, Shivam Rajput, Kunal Goswami  
**Target:** AI/ML and Computer Vision conference  
**Source:** `journal_manuscript.pdf`, seven-page preprint  
**Status:** Research development plan — proposed experiments are not completed results.

## 1. Recommended title and scope

**Damage2Cost: Component-Aware Deep Learning and Uncertainty-Aware Repair Cost Estimation for Vehicle Damage Assessment**

Alternative: **From Pixels to Prices: A Component-Aware Vision-Actuarial Framework for Vehicle Damage Assessment and Repair Cost Estimation**.

Use these titles only if actual paired image-cost validation is completed. Otherwise use **Damage2Cost: Component-Aware Vehicle Damage Assessment with Preliminary Catalog-Based Repair Cost Estimation**.

The conference paper should focus on visible exterior damage, affected panels, ordinal severity, repair action and preliminary cost ranges. Consumer mobile applications, automated claims workflows and multi-view inspection belong primarily to the subsequent journal and commercial phases.

## 2. Audit of existing results

| Module | Reported baseline | Required change | Priority |
|---|---|---|---|
| Detection | mAP50 0.6494; mAP50–95 0.4925 | Improve small defects and evaluate standard AP | Critical |
| Crack detection | AP50 0.2736 | High-resolution features and tiled inference | High |
| Crop classification | Accuracy 94.13%; macro-F1 0.9539 | Evaluate predicted crops and full pipeline | Critical |
| Panel mapping | Accuracy 87.33%, 150 boxes | Expand annotation and compare segmentation | High |
| Front/rear bumper | F1 0.4545/0.5714 | Viewpoint-aware component reasoning | High |
| Severity | Accuracy 62.04%; DSI agreement 25% | Ordinal learning and independent calibration | Critical |
| Copart pricing | MAE $4,701.78; R² 0.4528 | Separate tabular experiment from genuine visual-cost validation | Critical |
| Quantile intervals | 86.62% coverage at nominal 90%; mean width $18,350.30 | Independent conformal calibration | High |
| VeHIDE transfer | F1 0.2724 | Harmonized taxonomy and external testing | Critical |
| INR catalog | 2,525 entries, 22 makes, 119 models | Validate against workshop quotes and invoices | Critical |

Source: manuscript pp. 4–7, Tables II–VI. These results have not been independently reproduced.

## 3. Step-by-step implementation plan

### Step 01 — Freeze and reproduce the baseline (week 1)
- [ ] Archive existing code, weights, configurations and metrics under a versioned Git tag.
- [ ] Record Python, PyTorch, Ultralytics, CUDA versions, hardware, random seeds and training time.
- [ ] Reproduce every baseline using the original splits; document discrepancies.
- [ ] Audit dataset licenses, duplicate images, vehicle identities and train/test overlap.
- [ ] Freeze a test protocol before new model selection. Because the old test results are already known, obtain a fresh independent test set for final confirmation where possible.

**Deliverable:** baseline report, split manifests, environment lockfile and reproducible commands.

### Step 02 — Collect genuine paired repair data (start week 1; continue in parallel)
The existing Copart visual features are simulated from adjuster triage, not extracted from photographs. Table V shows actuarial + triage MAE $4,672.92 versus full pipeline MAE $4,701.78. The existing experiment therefore does not establish incremental visual value.
- [ ] Contact workshops and authorized service centers; obtain consent and institutional ethics guidance where applicable.
- [ ] Start with a 100-case pilot; aim for 300–500 independent cases if feasible. Determine final sample needs from pilot variance and expected effect size.
- [ ] Capture pre-repair close-up and contextual photographs, make/model/year/variant, panel, damage type, severity, repair action, location and date.
- [ ] Record parts, labor, paint, tax, quoted cost and final paid invoice separately.
- [ ] Remove identifying information, plates and unnecessary VINs; restrict raw invoice access.
- [ ] Group all photographs of one vehicle/repair event into one split. Hold out workshops or dates for external evaluation if feasible.
- [ ] Ensure no post-repair information, actual invoice totals or target-derived features enter model inputs.

**Deliverable:** paired dataset, data dictionary, consent/license documentation, grouped splits and dataset card.

**Decision gate:** If paired data cannot be secured, retain Copart as a separate tabular benchmark and present INR pricing as a preliminary catalog estimator, not a validated image-to-cost model.

### Step 03 — Improve small-damage detection (weeks 2–4)
- [ ] Compare YOLOv8n, YOLOv8s and YOLO11n/s using identical splits and comparable training budgets.
- [ ] Test input sizes 640, 800 and 1024 separately.
- [ ] Evaluate a P2 high-resolution detection head, class-balanced loss and SAHI tiled inference individually before combining them.
- [ ] Add realistic reflection, lighting, blur and scale augmentation; inspect labels after transforms.
- [ ] Include negative images with reflections, dirt and undamaged panels.
- [ ] Select the best validation configuration based on AP and latency, not test results.

**Metrics:** mAP50, mAP50–95, AP-small, per-class AP, precision, recall, F1, peak VRAM and end-to-end latency. Report tile overlap and duplicate suppression settings.

### Step 04 — Validate crop refinement (weeks 3–4)
- [ ] Keep EfficientNet-B0 as baseline; compare MobileNetV3 or a larger backbone only if justified.
- [ ] Test padding 0%, 10%, 15%, 20%, 25% on validation data.
- [ ] Compare ground-truth crops with matched predicted crops; report unmatched detections and missed defects separately.
- [ ] Compare detector-only versus detector-plus-refinement using full-image AP and F1.

**Deliverable:** confusion matrices, crop protocol and end-to-end comparison.

### Step 05 — Upgrade component localization (weeks 3–5)
- [ ] Retain the original spatial/HSV heuristic as baseline.
- [ ] Add viewpoint classification; test sensitivity to red body paint, lighting and occlusion.
- [ ] Train or adapt lightweight panel segmentation using licensed annotations.
- [ ] Assign damage masks to panel masks using overlap: S(i,k) = area(M_i intersect P_k) / area(M_i).
- [ ] Allow multiple affected panels and deduplicate repair charges by physical panel identity, not just class name.
- [ ] Aim for 500–1,000 independently annotated instances if feasible; use two annotators and adjudication.

**Metrics:** panel macro-F1, per-panel recall, mask IoU/AP, annotator agreement and runtime.

### Step 06 — Replace heuristic severity with ordinal learning (weeks 4–6)
- [ ] Define minor/moderate/severe visible-damage criteria with workshop experts.
- [ ] Compare original ResNet-18, ordinal ResNet-18 and component-aware ordinal model.
- [ ] Use damage category, panel-relative mask area, number of panels and visible deformation.
- [ ] Learn severity thresholds on training/validation data; do not tune on test data.
- [ ] Treat no detections as unknown or abstain, not automatically minor.
- [ ] Distinguish visible severity from hidden mechanical damage and repair-versus-replace decisions.

**Metrics:** accuracy, macro-F1, balanced accuracy, quadratic weighted kappa, ordinal MAE and extreme misclassification rate.

### Step 07 — Build and validate hybrid pricing (weeks 6–8)
- [ ] Verify Copart target `repairCost` provenance; distinguish estimated repair cost from auction price and actual invoices.
- [ ] Keep USD Copart and INR workshop targets separate.
- [ ] Compare median, metadata-only, actual image-only, catalog-only, visual+metadata and catalog-residual models on the same paired cases.
- [ ] Benchmark HistGBR, CatBoost and LightGBM; consider a small fusion MLP only if sample size supports it.
- [ ] Implement residual correction: predicted cost = catalog estimate + learned residual; enforce nonnegative output.
- [ ] Validate repair/repaint/replace rules with technicians; a flat tire or crack does not always require replacement.
- [ ] Audit catalog part compatibility, missing roof/quarter-panel prices, regional labor rates, tax applicability and price timestamps.
- [ ] Report lookup fallback frequency and separate accuracy by fallback tier.

**Metrics:** MAE, MedAE, RMSE, R², WAPE, percentage within ±10/20/30%, subgroup errors and paired bootstrap confidence intervals. Use invoice and quote targets separately.

### Step 08 — Calibrate uncertainty (weeks 7–9)
- [ ] Train lower/upper quantile models on training data; use a distinct calibration split.
- [ ] Implement conformalized quantile regression (CQR). Score = max(lower − actual, actual − upper).
- [ ] Use the finite-sample conformal quantile at rank ceil((n_cal+1) × 0.90), with appropriate handling of small calibration sets.
- [ ] Compare raw quantile and conformal intervals on untouched test data; handle quantile crossing consistently.
- [ ] Report coverage, mean/median interval width, interval score and coverage by cost/vehicle/damage subgroup.
- [ ] Label catalog heuristic bands as heuristic ranges unless empirically calibrated.
- [ ] Add abstention for poor images, unknown parts and unusually wide intervals.

**Caution:** CQR marginal coverage assumes exchangeability; it does not guarantee coverage for every subgroup or shifted market.

### Step 09 — Cross-domain robustness (weeks 7–10)
- [ ] Document CarDD–VeHIDE class mapping and excluded classes.
- [ ] Evaluate CarDD-only zero-shot, augmented CarDD, and CarDD + VeHIDE training data on identical untouched VeHIDE cases.
- [ ] Use confidence-ranked IoU-based AP rather than estimated AP.
- [ ] Reconcile the manuscript's F1 retention denominator 0.531 with its main CarDD F1 0.6961; compare only matching protocols.
- [ ] Evaluate an independent workshop-photo set, including no-damage images.

### Step 10 — Explainability, efficiency and statistics (weeks 9–11)
- [ ] Produce actual model-generated masks, Grad-CAM examples and SHAP plots; do not treat attributions as causal proof.
- [ ] Trace itemized costs to catalog sources and repair assumptions.
- [ ] Report failure cases, including reflections, multi-panel damage, unseen models and hidden damage.
- [ ] Run key experiments with at least three seeds where feasible; report mean ± SD and paired case-level bootstrap intervals.
- [ ] Benchmark end-to-end latency including preprocessing, crops, tiling and pricing on declared hardware.
- [ ] Keep lightweight experiments compatible with 4 GB GPU where practical; use cloud GPU for larger training jobs if needed.

### Step 11 — Rewrite and review (weeks 10–12)
- [ ] Rewrite abstract after results are frozen; remove unsupported claims of visual pricing superiority.
- [ ] State only completed, empirically supported contributions.
- [ ] Verify every citation, DOI, dataset license and comparison against original publications.
- [ ] Confirm author affiliations, contribution statements, funding and conflicts of interest.
- [ ] Use official conference template, page limit, anonymity and supplementary rules.
- [ ] Have every author approve the final paper and reproduce key tables.

## 4. Proposed architecture

```mermaid
flowchart TD
 A[Vehicle photo] --> B[Image quality gate]
 B --> C[Small-damage-aware detector and masks]
 C --> D[Crop refinement and panel mapping]
 D --> E[Ordinal visible severity]
 E --> F[Structured visual features]
 M[Vehicle metadata] --> G[Hybrid pricing]
 F --> G
 K[Regional parts and labor catalog] --> G
 G --> H[Calibrated prediction interval]
 H --> I[Itemized report and human review flag]
```

The Copart tabular benchmark remains a separate experimental branch until genuine paired US photographs and target records are available.

## 5. Required experiment matrix

| ID | Comparison | Primary outcome |
|---|---|---|
| E01 | Original pipeline reproduction | Baseline consistency |
| E02 | Detector variants | mAP50–95 and latency |
| E03 | Resolution/P2/loss/SAHI ablations | AP-small and crack AP |
| E04 | Detector-only vs crop refinement | Full-image AP |
| E05 | Spatial/HSV vs viewpoint vs panel masks | Panel macro-F1 |
| E06 | Standard vs ordinal severity | Weighted kappa and macro-F1 |
| E07 | Metadata vs actual images vs fusion | Paired test MAE |
| E08 | Catalog vs direct regression vs residual | Paired test MAE |
| E09 | Raw quantiles vs CQR | Coverage and width |
| E10 | Zero-shot vs domain adaptation | External AP and F1 |
| E11 | Workshop holdout and price-tier analysis | External MAE |
| E12 | Full pipeline efficiency and failure analysis | Latency and abstention risk |

Use identical splits for each comparison. Predefine primary metrics and selection criteria. Report negative findings; do not invent target achievements.

## 6. Manuscript structure and word budget

Planning assumption: IEEE-style six-to-eight-page paper. Actual conference rules override this budget. A figure-heavy six-page paper may require substantially fewer words.

| Section | Target words | Required content |
|---|---:|---|
| Abstract | 200 | Problem, method, verified results, limitation |
| I. Introduction | 550 | Gap, research question, 3–4 supported contributions |
| II. Related Work | 500 | Detection, panels, severity, pricing, uncertainty |
| III. Methodology | 1,250 | Architecture, equations, algorithms, assumptions |
| IV. Experimental Setup | 550 | Data, splits, training, metrics, hardware |
| V. Results and Analysis | 1,000 | Comparisons, ablations, intervals, external evaluation |
| VI. Discussion | 350 | Limitations, ethics, practical applicability |
| VII. Conclusion | 150 | Verified findings and future work |
| **Total** | **4,550** | Excludes references; provisional |

### Section-specific corrections to the existing manuscript
- Page 1: shorten title and abstract; distinguish crop accuracy from detection AP and proxy pricing from actual visual-cost validation.
- Pages 1–2: reduce repetitive contributions; establish novelty through controlled comparisons rather than model stacking.
- Pages 3–4: update Fig. 1; distinguish trained versus heuristic modules; document DSI parameters and component priors.
- Page 5: clarify whether crops are ground-truth or predicted; reconcile data3a validation counts 245 versus 248; expand panel annotation protocol.
- Page 6: explicitly report that full proxy model underperforms actuarial+triage; reconcile 45/47-feature configurations and differing full-model metrics; report calibration and test separately.
- Pages 6–7: distinguish hypothesized causes of cost outliers from verified inspection findings; reconcile F1 retention denominator; replace estimated AP with standard evaluation.
- Page 7: replace “clinical deployment” with operational deployment; correct “Phase 11”; verify references and remove journal preprint headers for conference submission.

## 7. Figures and tables

Prioritize one architecture diagram, one qualitative detection/panel figure, one uncertainty/failure figure, a dataset table, a visual benchmark table and a pricing/ablation table. Move secondary confusion matrices and detailed hyperparameters to supplementary material if allowed. Use readable vector figures and consistent units. Never substitute illustrative web images for experimental outputs.

## 8. Repository organization

```text
Damage2Cost/
  configs/                 # Versioned experiment configurations
  data/                    # Restricted raw data; processed data and split manifests
  src/
    preprocessing/
    detection/
    segmentation/
    classification/
    component_mapping/
    severity/
    pricing/
    uncertainty/
    explainability/
    pipeline.py
  experiments/             # Baselines, ablations, external evaluation
  tests/                   # Unit and integration tests
  results/                 # Metrics, predictions, figures, failure cases
  paper/                   # main.tex, references.bib, figures, supplement
  README.md
  requirements.txt
  CITATION.cff
```

## 9. Publication decision gates

- [ ] Genuine paired data available, or pricing claims explicitly narrowed.
- [ ] Visual improvement demonstrated on a locked test set, or negative results reported.
- [ ] Severity and panel performance independently evaluated.
- [ ] Uncertainty coverage and width reported without unsupported guarantees.
- [ ] Catalog verification distinguished from real-world invoice accuracy.
- [ ] All numerical claims traceable to saved predictions and scripts.
- [ ] Conference requirements and citations verified.

## 10. Post-conference research and commercialization

**Journal extension:** larger paired datasets, multi-view fusion, 360-degree inspection, vehicle identification, regional price adaptation and independent prospective evaluation. Disclose the conference paper and clearly identify substantial new contributions according to the journal's policy.

**Consumer product:** guided photo capture, vehicle details, visible damage report, estimated repair range and consent-based sharing. Estimates are preliminary and cannot establish liability or hidden damage.

**Insurance product:** secure claim intake, itemized estimates, uncertainty-based human review, audit logs and workshop integration. Do not automate claim rejection or settlement without further validation, governance and regulatory review.

## 11. Key assumptions and blockers

This roadmap proposes new methods, a 12-week schedule, provisional word counts and sample-size planning targets. None is an achieved result or acceptance guarantee. The major blocker is access to authentic paired repair data. The specific conference, deadline, data permissions and available compute have not been confirmed. Existing bibliography and code have not been independently verified. Prioritize paired validation and controlled experiments over adding unnecessary architectures.
