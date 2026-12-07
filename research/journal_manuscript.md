# Decoupled Vision-Actuarial Vehicle Damage Appraisal and Dual-Mode Repair Cost Estimation with Uncertainty Quantification

**Authors:** Sangram Adhikary, Shivam Rajput, Kunal Goswami  
*(Authors' institutional affiliation and corresponding e-mail to be finalized prior to journal submission.)*

---

## Abstract

Automating motor insurance claim assessment requires bridging pixel-level visual inspection with heterogeneous actuarial repair pricing. While recent vision benchmarks localize exterior defects, most terminate at bounding boxes, segmentation masks, or qualitative severity labels without producing calibrated monetary estimates or itemizing regional spare-part replacements. Conversely, end-to-end pixel-to-price regression neglects decisive economic determinants such as vehicle depreciation, powertrain operability, and manufacturer pricing tiers. This study presents an interpretable, five-stage vision-actuarial pipeline coupled with a dual-mode pricing backend serving both North American salvage appraisal (USD) and Indian workshop parts estimation (INR). Stage 1 employs a class-weighted YOLOv8n detector on the CarDD dataset ($N=374$ test images), achieving $0.6494$ $\text{mAP}_{50}$ at $13.09\,\text{ms}$ per image. Stage 2 refines fine surface textures on $15\%$ context-padded crops using EfficientNet-B0 ($94.13\%$ accuracy, $0.9539$ macro-F1 across $784$ instances). Stage 3 maps localized defects onto a standardized 10-panel automotive ontology via spatial Gaussian priors and upper-fascia HSV red taillight analysis, raising human-validated component accuracy from $84.67\%$ to $87.33\%$ and rear-bumper F1 from $0.0000$ to $0.5714$. Stage 4 pairs a calibrated Damage Severity Index (DSI) with a ResNet-18 whole-image severity classifier ($62.04\%$ accuracy on `data3a`). Stage 5 fuses structured damage descriptors with actuarial metadata in a log-space `HistGradientBoostingRegressor` trained on $13{,}424$ Copart lots ($N=2{,}878$ test lots; MAE $\$4{,}701.78$, MedAE $\$3{,}048.67$, $R^2=0.4528$), outperforming an analytical visual-only proxy baseline by $\$2{,}175.88$ MAE ($31.64\%$) while generating $90\%$ LightGBM quantile intervals with $86.62\%$ empirical coverage. Feature ablation reveals that vehicle metadata and adjuster triage ($R^2=0.4597$) dominate predictive variance, whereas heuristic visual scalars yield negligible gains over triage metadata—motivating a deterministic 6-tier fallback engine over $2{,}525$ CarDekho INR OEM catalog entries across $22$ makes. Zero-shot evaluation on VeHIDE ($250$ images) demonstrates $51.29\%$ F1 retention ($0.2587$ estimated $\text{mAP}_{50}$), establishing clear operational boundaries for multimodal claim deployment.

**Keywords:** Automated vehicle damage assessment, computer vision, object detection, automotive component ontology, gradient boosted regression, quantile prediction intervals, insurance claims automation.

---

## 1. Introduction

Physical vehicle inspection remains a critical operational bottleneck across motor insurance underwriting, salvage auction triage, and collision repair quoting. Manual field appraisals depend heavily on human adjuster availability, introduce multi-day settlement latency, and contribute substantially to claim leakage through inconsistent labor or replacement estimates [10]. Rapid consumer adoption of smartphone-captured accident photographs has stimulated substantial interest in automated visual appraisal; however, translating unconstrained exterior photographs into economically grounded and auditable monetary estimates remains largely unresolved.

First-generation computer vision architectures established the viability of detecting surface damage categories such as scratches, dents, cracks, and shattered glass [1], [10]. Nevertheless, four systemic gaps constrain end-to-end adoption in real-world insurance and repair workflows:

1. **Disconnect Between Visual Perception and Repair Economics:** Public vision corpora including CarDD [1] and VeHIDE [5] omit component part identifiers, vehicle valuation metadata, and audited repair invoices. Meanwhile, industrial claim datasets linking mobile images to repair-versus-replace outcomes remain proprietary [6].
2. **Failure of Naive Image-to-Cost Mapping:** Identical surface deformations yield drastically different workshop bills across economy and luxury marques, vehicle model years, and drivetrains due to depreciation curves, ADAS-integrated bumper assemblies, and tier-dependent labor tariffs. Black-box visual regressors devoid of actuarial context cannot resolve this monetary variance and fail claim auditability mandates.
3. **Component Localization Annotation Cost and Ambiguity:** Supervised body-part segmentation models necessitate expensive dense polygon labeling across 10–15 exterior panels [2], [7], whereas single-view images frequently suffer from bilateral geometric confusion between front and rear bumpers.
4. **Absence of Calibrated Uncertainty and Regional Catalog Grounding:** Point-valued cost regressors conceal heteroscedastic estimation risk on high-value structural claims, and prior machine-learning pricing studies frequently rely on heuristic percentage resale deductions [4] or rigid small lookup tables [9] rather than comprehensive OEM part pricing catalogs.

To overcome these barriers without requiring scarce large-scale paired image-and-invoice corpora, this work introduces a modular, inductively decoupled five-stage appraisal framework integrated with a dual-mode economic engine. Specifically, we formulate and empirically investigate the central research question: *Can structured visual damage representations—explicitly encoding damage category, anatomical panel ontology, and calibrated severity indices alongside vehicle actuarial attributes—produce superior and interpretable repair cost estimates compared with visual-only regression proxies?*

The main contributions of this study are summarized as follows:

- **Decoupled Five-Stage Vision-Actuarial Architecture:** We chain lightweight YOLOv8n localization, EfficientNet-B0 context-padded crop classification, zero-annotation spatial component reasoning, calibrated Damage Severity Index (DSI) scoring with isolated ResNet-18 visual triage, and log-space gradient boosting regression across specialized public datasets (`CarDD`, `data3a`, `Copart`).
- **Lightweight Component Ontology with HSV Taillight Disambiguation:** Rather than training parameter-heavy semantic segmentation networks, we formalize a 10-panel automotive ontology fusing deterministic damage semantics, 2D Gaussian perspective priors, and upper-fascia HSV red-pixel analysis that resolves front-versus-rear bumper ambiguity, improving human-validated accuracy to $87.33\%$ and raising rear-bumper F1 from $0.0000$ to $0.5714$.
- **Heteroscedastic Uncertainty and Empirical Triage Ablation:** We construct asymmetric $90\%$ prediction intervals via LightGBM pinball-loss quantile regression ($86.62\%$ empirical coverage on $2{,}878$ held-out test lots) and conduct structured triage ablation separating true vehicle metadata dominance from proxy visual features.
- **Multi-Market Deterministic OEM Catalog Grounding and Cross-Domain Auditing:** Complementing the North American Copart salvage model, we engineer a deterministic 6-tier fallback cost engine backed by $2{,}525$ scraped Indian CarDekho spare-part listings spanning $22$ makes, incorporating GST, segment labor/paint rates, and single-piece panel deduplication. Furthermore, we quantify zero-shot transfer on VeHIDE and synthesize a five-stage failure taxonomy.

---

## 2. Related Work

Research in automated vehicle damage appraisal spans four tightly coupled subproblems: curated visual datasets, exterior component localization, damage severity assessment, and monetary claim valuation.

| Study (Year) | Dataset (Scale) | Primary Methodology | Part / Panel Reasoning | Cost / Price Modeling | Key Limitation / Gap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Dhieb et al. (2019) [10] | Custom vehicle damage images | Inception-ResNetV2 + Instance Segmentation | Damage contours | Qualitative severity tiers | No component ontology or monetary regression |
| Pasupa et al. (2022) [7] | Annotated car-parts corpus | Mask R-CNN, HTC semantic/instance seg. | Dense pixel masks | None | High annotation cost; no defect or cost stage |
| Wang et al. (2023) [1] | CarDD (4,000 imgs, >9k inst.) | VGG16 cleaner + ResNet-101 DCN+ | None | None | Omits part identity, severity ground truth, and cost |
| Mallios et al. (2023) [6] | Proprietary Liberty Mutual mobile photos | Multi-angle CNN part & damage decomposition + metadata | Component segmentation | Repair vs. replace / severity tiers | Closed dataset/code; not publicly reproducible |
| Ma et al. (2024) [2] | Proprietary OE & OEM claims photos | MobileNet + DeepLabV3+ (EfficientNet-B5) + Multi-view | 13 segmented part classes | None | Explicitly defers direct repair cost estimation |
| Kulkarni et al. (2024) [4] | Car damage + CarDekho Used Cars (8k) | YOLOv5 (4 classes) + AdaBoost resale model | None | Resale value w/ heuristic rules (5–50%) | Models used-car depreciation, not workshop repair bills |
| Lee et al. (2024) [8] | TQVCD (2,300 3/4-view imgs) | ResNet/DenseNet/ViT + RGB/gray ensemble | Front vs. rear view only | None | Whole-image 6-class label; no bbox localization or cost |
| Aithal S. et al. (2024) [9] | Car & bike damage imagery | Mask R-CNN + YOLOv5 + Fixed cost matrix | Static lookup | Fixed pricing rules | Low detection F1 ($0.39$); lacks probabilistic bounds |
| Peng et al. (2025) [3] | CDDM (3,967 imgs, 4,414 pairs) | MVA-CDD (SuperPoint/Glue + SOLOv2) | 9 components × 3 severities | None | Evaluates joint vision tasks only; no repair cost |
| Hoang et al. (2025) [5] | VeHIDE (13,945 imgs, >32k inst.) | Detection, Mask R-CNN, SOD benchmarks | Part-context free | None | Visual detection benchmark only |
| **Proposed (Ours)** | **CarDD + VeHIDE + data3a + Copart (19,178) + CarDekho (2,525)** | **YOLOv8n + EfficientNet-B0 + Spatial Ontology/HSV + ResNet-18/DSI + HistGBR/Quantiles** | **10 panels (zero part masks)** | **Log-USD w/ 90% PI + INR OEM Catalog** | **Decoupled visual-copart bridge; external panels only** |

### 2.1 Vision Datasets and Damage Localization
Early insurance vision frameworks focused on deep transfer learning over generic convolutional backbones. Dhieb et al. [10] demonstrated that fine-tuned Inception-ResNetV2 paired with instance segmentation surpasses VGG16 for damage contouring and categorical severity grading to curb claims leakage. Public research accelerated following the release of CarDD by Wang et al. [1], containing 4,000 images across six defect categories (`dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, `tire flat`) and a strong DCN+ detector ($57.0$ Mask AP; $78.8$ $\text{AP}_{50}^{bb}$). Hoang et al. [5] expanded dataset scale through VeHIDE (13,945 images, >32,000 annotations across eight damage classes), benchmarking detection and salient object masks. While valuable for visual localization, neither CarDD nor VeHIDE captures vehicle metadata or repair invoices. Lee et al. [8] sidestepped pixel annotation via the Three-Quarter View Car Damage (TQVCD) dataset (2,300 photographs) and fused RGB and grayscale CNN/ViT ensembles, yet restricted inference to global 6-class labels without spatial localization.

### 2.2 Component Localization and Multi-View Severity Assessment
Financial repair liability varies drastically by struck panel (e.g., welded quarter panels versus bolt-on fenders). Pasupa et al. [7] compared semantic and instance segmentation architectures (Mask R-CNN, HTC) for automated car-part parsing, demonstrating strong pixel accuracy but substantial mask annotation effort. In production claims pipelines, Ma et al. [2] coupled MobileNet vehicle gating, DeepLabV3+ with EfficientNet-B5 across 13 exterior part classes, and multi-view consensus ($K_{\text{agree}}$) across three damage tiers—explicitly flagging direct monetary repair pricing as unaddressed future work. Similarly, Peng et al. [3] introduced CDDM (3,967 images; 4,414 distant/close-up view pairs) and MVA-CDD (SuperPoint, SuperGlue, and SOLOv2 score fusion, attaining $30.9\%$ $\text{AP}_{50}^{\text{seg}}$), offering fine 27-class part-severity recognition without connecting predictions to monetary repair schedules.

### 2.3 Bridge to Monetary Valuation and Insurance Pricing
End-to-end cost forecasting remains comparatively scarce in open literature. Mallios et al. [6] demonstrated that combining multi-angle customer mobile photos, component segmentation, and structured vehicle attributes improves insurance severity and repair-versus-replace prediction; however, their evaluation rests on proprietary Liberty Mutual claim files withheld from public release. In open-data literature, Aithal S. et al. [9] combined YOLOv5 ($71.9\%$ accuracy, $0.39$ overall F1) and Mask R-CNN outputs with fixed lookup matrices for basic consumer estimates without prediction intervals or actuarial aging terms. Focusing on the Indian market, Kulkarni et al. [4] trained AdaBoost on an 8,000-record Kaggle CarDekho used-car corpus ($R^2=0.9271$) and penalized predicted vehicle resale value using fixed $5$–$50\%$ severity discounts derived from YOLOv5 detections rather than estimating workshop replacement costs. Our system resolves both limitations by delivering calibrated probabilistic USD salvage ranges alongside a grounded 2,525-part Indian OEM replacement estimator.

---

## 3. Proposed Methodology

Given a vehicle photograph $I \in \mathbb{R}^{H \times W \times 3}$, vehicle attributes $\mathbf{x}_{\text{veh}}$ (make, model, year, body style, drivetrain), and optional triage metadata $\mathbf{x}_{\text{tri}}$, our framework generates itemized structural diagnoses and calibrated cost bounds across five auditable stages:

```text
[Raw Vehicle Image + Vehicle Metadata]
   ├─► Stage 1: YOLOv8n (640x640, Sqrt-InvFreq Weights) ──────────► Candidate Boxes b_i
   │      └─► Stage 2: EfficientNet-B0 (224x224, +15% Context Pad) ─► Refined Damage Class d_i
   │             └─► Stage 3: 10-Panel Ontology & HSV Taillight Cue ► Panel k_i & Copart Sector
   │                    └─► Stage 4a: Analytical DSI (5–99)
   ├─► Stage 4b: ResNet-18 Global Triage (Minor/Moderate/Severe) [Isolated UI Branch]
   └─► Stage 5: Dual Cost Backend
          ├─ Mode A (US Actuarial USD): HistGBR + LightGBM 90% Quantile Intervals
          └─ Mode B (India Workshop INR): CarDekho 2,525 OEM Parts 6-Tier Catalog + 18% GST
```

Let $\mathcal{C}_{\text{dmg}} = \{\text{dent}, \text{scratch}, \text{crack}, \text{glass shatter}, \text{lamp broken}, \text{tire flat}\}$ denote the damage taxonomy and $\mathcal{C}_{\text{comp}}$ denote the 10-panel external vehicle ontology.

### 3.1 Stage 1: Anchor-Free Damage Localization (YOLOv8n)
To preserve deployability within $4\,\text{GB}$ GPU memory budgets while resolving fine paint scratches, Stage 1 uses the anchor-free YOLOv8 nano detector ($\approx 3.2\,\text{M}$ parameters) [11] at $640 \times 640$ resolution, producing $K$ detections $\{b_i\}_{i=1}^{K}$ where $b_i = (x_{c,i}, y_{c,i}, w_i, h_i, s_i, \hat{c}_i^{(1)})$ denotes normalized bounding coordinates in $[0,1]^4$ and detection confidence $s_i$.

Across its $8{,}740$ labeled instances, CarDD exhibits an $11.3{:}1$ class imbalance between frequent `scratch` ($3{,}595$) and rare `tire flat` ($319$) defects. To prevent systematic under-recall on safety-critical mobility failures, we weight the classification loss using normalized smoothed inverse square-root class frequencies:

$$\omega_c = \frac{N_c^{-1/2}}{\frac{1}{|\mathcal{C}_{\text{dmg}}|} \sum_{k \in \mathcal{C}_{\text{dmg}}} N_k^{-1/2}}$$

producing multipliers $[0.5894, 0.4957, 0.9918, 1.1389, 1.1202, 1.6641]$ optimized jointly with Complete IoU (CIoU), Distribution Focal Loss (DFL), and Binary Cross-Entropy (BCE).

### 3.2 Stage 2: Context-Padded Texture Refinement (EfficientNet-B0)
Global object detectors evaluate proposals at coarse feature strides, causing surface texture ambiguity between deep scratches, paint cracks, and shallow panel dents. For each Stage 1 pixel box $(x_{1,i}, y_{1,i}, x_{2,i}, y_{2,i})$, Stage 2 adds $15\%$ contextual margin ($\delta = 0.15$) on each side relative to box width $b_{w,i} = x_{2,i}-x_{1,i}$ and height $b_{h,i} = y_{2,i}-y_{1,i}$:

$$c_{x1,i} = \max(0, \lfloor x_{1,i} - \delta b_{w,i} \rfloor), \quad c_{x2,i} = \min(W, \lfloor x_{2,i} + \delta b_{w,i} \rfloor)$$

with analogous vertical bounds $(c_{y1,i}, c_{y2,i})$. Valid patches ($\ge 8\,\text{px}$ per side) are resized to $224 \times 224$ and classified via an EfficientNet-B0 backbone [12] with dropout ($p=0.30$), a $256$-unit projection layer, and a 6-class softmax head trained under label-smoothed ($\epsilon=0.05$) weighted cross-entropy, outputting refined label $d_i$ and confidence $p_i$.

### 3.3 Stage 3: 10-Panel Ontology & HSV Taillight Disambiguation
To avoid dense pixel-level car-part annotation [2], [7], Stage 3 projects every refined defect $(d_i, b_i)$ onto a standardized 10-panel ontology:

$$\mathcal{C}_{\text{comp}} = \{\text{front\_bumper}, \text{rear\_bumper}, \text{hood}, \text{door}, \text{fender}, \text{quarter\_panel}, \text{roof}, \text{windshield\_glass}, \text{lamp}, \text{wheel\_tire}\}$$

Panel assignment executes a three-step inference protocol:
1. **Deterministic Semantic Shortcut:** Functional defects uniquely associated with single assemblies—`tire flat` $\mapsto$ `wheel_tire`, `lamp broken` $\mapsto$ `lamp`, and `glass shatter` $\mapsto$ `windshield_glass`—bypass spatial inference with calibrated confidence $\min(0.99, 0.95 p_i + 0.04)$.
2. **2D Gaussian Spatial Prior & Damage Affinity Fusion:** For structural classes (`dent`, `scratch`, `crack`), each component $k$ carries canonical centroid $(\mu_{x,k}, \mu_{y,k})$, spatial spread $(\sigma_{x,k}, \sigma_{y,k})$, preferred aspect ratio $\alpha_k$, penalty $\lambda_k$, and base prior $\pi_k$. Lateral symmetry for bilateral panels (`fender`, `quarter_panel`, `lamp`) is enforced via $d_{x,i} = \min(|x_{c,i} - 0.25|, |x_{c,i} - 0.75|)$. Spatial softmax probabilities multiply damage-affinity weights $A(d_i, k)$:

$$S_i(k) \propto A(d_i, k) \cdot \operatorname{softmax}_k \!\left( -\frac{1}{2}\left[\frac{d_{x,i}^2}{\sigma_{x,k}^2} + \frac{(y_{c,i}-\mu_{y,k})^2}{\sigma_{y,k}^2}\right] - \lambda_k \left|\ln\frac{\text{ar}_i}{\alpha_k}\right| + \ln\pi_k \right)$$

where $\text{ar}_i = w_i / \max(10^{-4}, h_i)$. Assigned panels map deterministically to Copart primary sectors (`FRONT END`, `REAR END`, `SIDE`, `ROLLOVER`, `MINOR DENT/SCRATCHES`) and cost weights $\gamma_k \in [0.65, 1.80]$.
3. **Equalized Bumper Priors & Upper-Fascia HSV Taillight Cue:** Because front and rear bumpers share nearly identical lower-frame locations ($\mu_y = 0.80, \sigma_y = 0.12$), asymmetric priors previously suppressed `rear_bumper` predictions entirely ($\text{F1}=0.0000$). We equalize base priors ($\pi_{\text{front}}=\pi_{\text{rear}}=0.18$) and automatically disambiguate bumper hits (when viewpoint hints are absent) by computing the percentage of red pixels in the upper region $[0, \lfloor y_{c,i} H \rfloor]$ using OpenCV HSV ranges:

$$R_{\text{upper}} = \frac{100}{\lfloor y_{c,i} H \rfloor \cdot W} \sum_{y=0}^{\lfloor y_{c,i} H \rfloor} \sum_{x=0}^{W} \mathbb{I}\!\left[\, H_{xy} \in [0,10] \cup [170,180] \;\wedge\; S_{xy} \ge 80 \;\wedge\; V_{xy} \ge 60 \,\right]$$

If $R_{\text{upper}} > 0.5\%$, crimson taillight illumination is detected and the instance resolves to `rear_bumper`; otherwise to `front_bumper`.

### 3.4 Stage 4: Dual-Branch Severity Assessment
Stage 4 separates structured numerical severity indexing from qualitative whole-scene classification:
- **Analytical Instance Damage Severity Index (DSI):** Each defect $i$ receives a bounded severity score $\text{DSI}_i \in [5, 99]$ combining intrinsic damage severity $W_{\text{type}}(d_i) \in [0.35, 0.90]$, normalized area ratio $A_{\text{norm},i} = w_i h_i$, and component criticality $C_{\text{comp}}(k_i) \in [0.75, 1.50]$:

$$\text{DSI}_i = \operatorname{clip}\!\Big(100\big[0.45 W_{\text{type}} + 0.35\,\phi(A_{\text{norm},i}) + 0.20(C_{\text{comp}} - 0.7)\big](0.85 + 0.15 c_i),\, 5,\, 99\Big)$$

where $\phi(a) = \operatorname{clip}(2.5\sqrt{a}, 0.1, 1.5)$ and $c_i$ denotes component confidence, mapping to `minor` ($<38$), `moderate` ($[38, 72)$), and `severe` ($\ge 72$). Image-level `visual_dsi` equals $\max_i \text{DSI}_i$ (defaulting to $15.0$ when no damage is detected).
- **ResNet-18 Whole-Image Triage Branch:** A fine-tuned ResNet-18 classifier [13] (dropout $0.30$, 128-unit hidden layer, 3-class softmax trained on `data3a`) provides adjusters with whole-frame visual triage grades while remaining isolated from Stage 5 regression parameters.

### 3.5 Stage 5: Dual-Mode Actuarial & OEM Catalog Pricing
Extracted visual summaries (`visual_damage_count`, `visual_damaged_area_ratio`, `visual_dsi`, `visual_severity_grade`, `visual_primary_component`) feed two complementary pricing backends:

1. **Mode A — North American Actuarial Regression & 90% Quantile Intervals (USD):** A 57-dimensional matrix combines 12 standardized numerical features (`vehicle_age`, $\text{age}^2$, $\ln(1+\text{age})$, `is_operable`, `starts_only`, `has_secondary_damage`, `sector_cost_weight`, `base_sector_severity`, and 4 `visual_*` aggregates) with 45 one-hot columns spanning 5 categorical descriptors (`brand_tier`, `body_style_clean`, `drivetrain_clean`, `primary_damage_clean`, `visual_primary_component`). To tame heavy right-skewness ($\text{skewness}=3.26$), models target $z = \ln(y + 1)$ under squared error and invert predictions via $\hat{y} = \exp(\hat{z}) - 1$. A `HistGradientBoostingRegressor` serves as point estimator, paired with three independent LightGBM quantile models [14] trained with pinball loss at $\alpha \in \{0.05, 0.50, 0.95\}$ to bound asymmetric $90\%$ prediction intervals $[\hat{y}_{0.05}, \hat{y}_{0.95}]$.
2. **Mode B — Indian OEM Spare-Parts Catalog Cost Engine (INR):** For retail Indian workshop estimation, `PartCatalogCostEstimator` grounds itemized bills directly in 2,525 scraped CarDekho OEM listings across 22 makes (119 models). Scraper artifacts containing `( With Paint )` are pruned to avoid pricing distortion, and co-occurring detections on single-piece panels (`front_bumper`, `rear_bumper`, `hood`, `roof`) are deduplicated so a panel is never billed twice for part replacement. Each item selects `repaint_polish` (minor scratches), `repair_and_repaint` (dents/cracks preserving panel integrity), or `replace` (structural fracture, shattered glass, broken lamp, flat tire) using a 6-tier catalog resolution hierarchy (`exact_make_model` → `make_median` → `tier_median` → `global_tier_scaled` → `ontology_scaled` → `static_fallback`). Final INR estimates aggregate part charges, segment labor (INR 650/h economy, INR 950/h premium, INR 1,650/h luxury), body-style complexity ($1.10\times$ for SUV/truck/van bodies), base paint (INR 2,800 / INR 3,800 / INR 6,500), $18\%$ GST, and lookup-quality confidence bands ($[0.88, 1.15]$ all-exact, $[0.85, 1.20]$ mixed, $[0.80, 1.25]$ fallback).

---

## 4. Datasets and Experimental Setup

### 4.1 Multi-Source Corpus and Anti-Leakage Splits
- **CarDD (Detection & Crop Classification):** Partitioned into 2,816 train (6,211 boxes), 810 validation (1,744 boxes), and 374 held-out test images (785 boxes; 8,740 total instances across 6 classes). Stage 2 crop extraction produced 784 valid test patches.
- **VeHIDE (Cross-Domain Audit):** Converted 11,621 train (30,045 instances, filtering 1 degenerate polygon) and 2,324 validation (6,035 instances) records [5] into canonical YOLO labels, evaluating zero-shot transfer on 250 validation images (501 ground-truth boxes).
- **data3a (Whole-Image Severity):** Curated 1,631 valid images (559 severe, 538 moderate, 534 minor) under stratified 70/15/15 splits (1,141 train / 245 val / 245 test).
- **Copart Auction Dataset (Actuarial Pricing):** Filtered 26,144 raw rows (60 files collected Aug–Sep 2026) to $\$100 \le \text{repairCost} \le \$150{,}000$ and years 1990–2026, retaining $N=19{,}178$ unique lots (13,424 train / 2,876 val / 2,878 test; mean $\$13{,}713.06$, median $\$10{,}917.68$). Salvage/non-clear titles represent $91.27\%$ (17,504 lots) versus $8.73\%$ clear titles (1,674 lots). All scaling and one-hot encoding transformers were fitted strictly on the 13,424-lot training split. Because downloadable auction images are unavailable (`[PREMIUM]`), training-time `visual_*` features were simulated parametrically conditioned on verified adjuster triage fields (`damageDescription`, `runsDrives`), motivating explicit ablation in Section 5.
- **CarDekho Catalog (Indian OEM Grounding):** Compiled 2,525 INR OEM listings across 22 makes and 119 models (median part price INR 3,219, range INR 89–INR 236,045) covering 8 exterior panels directly with ontology scaling for `quarter_panel` and `roof`.

### 4.2 Training Hyperparameters
Stage 1 YOLOv8n trained up to 50 epochs (patience 15, batch 8, $640 \times 640$, FP16 AMP, $\text{lr}_0=0.01 \rightarrow 0.0001$ cosine decay, Mosaic 1.0 disabled in the last 10 epochs, MixUp 0.15, Copy-Paste 0.30). Stage 2 EfficientNet-B0 ran 25 epochs (patience 6 on validation macro-F1, AdamW $\text{lr}=3\times 10^{-4}$, weight decay $10^{-4}$, cosine annealing). Stage 4 ResNet-18 ran 25 epochs (patience 8, batch 16, AdamW $\text{lr}=2\times 10^{-4}$, label smoothing 0.05). Stage 5 benchmarks evaluated Ridge ($\alpha=10$), Random Forest (100 trees, depth 16), HistGradientBoosting (`max_iter=150`, depth 8, `lr=0.08`), XGBoost [15] (200 trees, depth 6, `lr=0.05`), and LightGBM (200 trees, depth 6, `lr=0.05`).

---

## 5. Experimental Results and Analysis

### 5.1 Stage 1 & Stage 2: Damage Detection and Crop Classification
On 374 held-out CarDD test images, YOLOv8n achieves $0.7012$ precision, $0.6911$ recall, $0.6961$ F1, $0.6494$ $\text{mAP}_{50}$ ($0.7168$ validation), and $0.4925$ $\text{mAP}_{50\text{--}95}$ at $13.09\,\text{ms}$/frame ($76.4\,\text{FPS}$). Applying Stage 2 EfficientNet-B0 onto $15\%$ context-padded crops across 784 test patches raises overall classification accuracy to **94.13%** with $0.9539$ macro-F1 and $0.9412$ weighted-F1 in $2.76\,\text{ms}$/crop.

| Damage Class | Stage 1 $\text{AP}_{50}$ | Stage 1 $\text{AP}_{50\text{--}95}$ | Stage 2 EffNet-B0 F1 |
| :--- | :---: | :---: | :---: |
| Glass Shatter | $0.9737$ | $0.8492$ | $0.9787$ |
| Tire Flat | $0.8719$ | $0.7882$ | $1.0000$ |
| Lamp Broken | $0.7820$ | $0.6335$ | $0.9645$ |
| Dent | $0.5080$ | $0.2920$ | $0.9292$ |
| Scratch | $0.4869$ | $0.2556$ | $0.9364$ |
| Crack | $0.2736$ | $0.1362$ | $0.9147$ |
| **Overall / Macro** | **0.6494** | **0.4925** | **0.9539 (94.13% Acc.)** |

### 5.2 Stage 3: Component Ontology & HSV Disambiguation Impact
Human-validated evaluation across 150 CarDD test boxes confirms the value of combining spatial priors with taillight color disambiguation. Equalizing bumper priors ($0.18$) and adding the $>0.5\%$ upper-fascia red-pixel detector elevated overall ontology accuracy from $84.67\%$ to **87.33%** ($131/150$), macro-F1 from $0.7943$ to **0.8477**, and weighted-F1 to **0.8818**. Critically, `rear_bumper` recovered from total suppression ($\text{F1}=0.0000$) to $\text{F1}=0.5714$ ($\text{precision}=0.6000$, $\text{recall}=0.5455$).

| Component Panel | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Door | $0.9792$ | $0.8704$ | $0.9216$ | 54 |
| Windshield Glass | $1.0000$ | $1.0000$ | $1.0000$ | 21 |
| Fender | $0.9286$ | $0.8667$ | $0.8966$ | 15 |
| Lamp | $1.0000$ | $1.0000$ | $1.0000$ | 14 |
| Rear Bumper | $0.6000$ | $0.5455$ | $0.5714$ | 11 |
| Hood | $0.7143$ | $1.0000$ | $0.8333$ | 10 |
| Front Bumper | $0.3571$ | $0.6250$ | $0.4545$ | 8 |
| Quarter Panel | $1.0000$ | $0.6667$ | $0.8000$ | 6 |
| Roof | $1.0000$ | $1.0000$ | $1.0000$ | 6 |
| Wheel / Tire | $1.0000$ | $1.0000$ | $1.0000$ | 5 |
| **Accuracy / Macro Avg.** | $0.8579$ | $0.8574$ | **0.8477** | **87.33% Acc. (N=150)** |

### 5.3 Stage 4: Severity Triage Findings
The isolated ResNet-18 whole-image severity classifier achieved $62.04\%$ accuracy and $0.6259$ macro-F1 on `data3a` test ($N=245$) at $3.73\,\text{ms}$/frame, with $32.1\%$ of misclassifications centered along the subjective `moderate`/`severe` boundary. Directly mapping analytical DSI cutoffs onto `data3a` validation images ($N=248$) yielded $25.00\%$ agreement because YOLOv8n emitted zero detections on $42.3\%$ of close-up/full-car `data3a` frames—confirming why Stage 4 isolates DSI as a continuous severity index rather than replacing whole-image ResNet-18 triage.

### 5.4 Stage 5: Actuarial Cost Regression, Uncertainty & Ablation
Validation comparison across 2,876 Copart lots showed gradient-boosted trees consistently surpass Ridge and Random Forest. Champion `HistGradientBoostingRegressor` achieved validation MAE $\$4{,}829.90$ ($R^2=0.3940$) and held-out test performance ($N=2{,}878$) of **MAE $\$4{,}701.78$**, **MedAE $\$3{,}048.67$**, **RMSE $\$7{,}557.87$**, **MAPE $57.77\%$**, **$R^2=0.4528$**, and **Log $R^2=0.4452$** ($\text{Log MAE}=0.3928$). LightGBM $90\%$ quantile intervals attained **86.62%** empirical PICP with MPIW $\$18{,}350.30$ and median width $\$16{,}398.86$.

| Model (Split) | MAE (\$) | MedAE (\$) | RMSE (\$) | MAPE | $R^2_{\mathrm{USD}}$ | $R^2_{\log}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Median (Val) | $6{,}914.54$ | $4{,}951.19$ | $10{,}656.73$ | $94.97\%$ | $-0.0652$ | $-0.0019$ |
| Random Forest (Val) | $4{,}930.40$ | $3{,}048.37$ | $8{,}156.54$ | $72.97\%$ | $0.3760$ | $0.3844$ |
| Ridge Regression (Val) | $4{,}894.81$ | $2{,}984.78$ | $8{,}203.91$ | $75.72\%$ | $0.3687$ | $0.3954$ |
| LightGBM (Val) | $4{,}837.74$ | $2{,}937.74$ | $8{,}037.95$ | $71.68\%$ | $0.3940$ | $0.4144$ |
| XGBoost (Val) | $4{,}832.94$ | $2{,}959.52$ | $8{,}040.51$ | $70.74\%$ | $0.3936$ | **0.4153** |
| **HistGBR (Val)** | **4,829.90** | $2{,}951.90$ | $8{,}038.18$ | $73.07\%$ | **0.3940** | $0.4089$ |
| **HistGBR (Test)** | **4,701.78** | **3,048.67** | **7,557.87** | **57.77%** | **0.4528** | **0.4452** |

Controlled paradigm and feature-ablation comparisons ($N=2{,}878$) isolate the sources of predictive power:

| Experiment | Feature Subset / Setup | Feats | MAE (\$) | $R^2_{\mathrm{USD}}$ |
| :--- | :--- | :---: | :---: | :---: |
| Paradigm A | Actuarial + Triage HistGBR | 47 | $4{,}672.92$ | $0.4592$ |
| Paradigm B | Analytical Visual-Only Proxy (`Ridge`) | 2 | $6{,}877.66$ | $-0.0339$ |
| **Paradigm C** | **Full Decoupled Pipeline** | **57** | **4,701.78** | **0.4528** |
| Triage Ablation | Dummy Median Baseline | 0 | $6{,}983.85$ | $-0.0684$ |
| Triage Ablation | Triage Tags Only | 28 | $6{,}748.49$ | $0.0040$ |
| Triage Ablation | Pure Vehicle Metadata Only | 19 | $4{,}997.44$ | $0.3774$ |
| Triage Ablation | Metadata + Adjuster Triage | 47 | $4{,}683.78$ | $0.4597$ |
| Triage Ablation | Full Multimodal Matrix | 57 | $4{,}695.99$ | $0.4551$ |

Paradigm C reduces MAE by **$\$2{,}175.88$ ($31.64\%$)** and raises $R^2$ by **$+0.4867$** over the analytical visual-only proxy (Paradigm B). However, triage ablation demonstrates that Pure Vehicle Metadata accounts for $R^2=0.3774$, adding human adjuster triage rises to $R^2=0.4597$ (`-$313.66` MAE), and appending simulated `visual_*` features yields near-parity ($R^2=0.4551$). Normalized feature importances confirm `vehicle_age` leads ($0.5875$, $r=-0.5384$), followed by `drivetrain_clean_FWD` ($0.0304$), `drivetrain_clean_RWD` ($0.0226$), `base_sector_severity` ($0.0223$), and `brand_tier_luxury` ($0.0167$). Luxury brands average $\$17{,}042.52$ vs. $\$13{,}182.43$ for standard brands, while inoperable vehicles incur $\$17{,}348.49$ vs. $\$11{,}902.77$ for drivable vehicles ($t=-23.83, p=3.63\times 10^{-120}$).

### 5.5 Indian OEM Catalog Verification & Cross-Stage Error Taxonomy
A 17-test `pytest` suite confirms Mode B deterministic behavior: `( With Paint )` duplicate entries are filtered, multi-hit single-piece panels (`front_bumper`, `rear_bumper`, `hood`, `roof`) are deduplicated, luxury rates enforce INR 1,650/h labor and INR 6,500 paint plus $18\%$ GST, and lookup confidence bands widen appropriately from $[0.88, 1.15]$ to $[0.80, 1.25]$. Cross-domain VeHIDE evaluation (250 images, 501 boxes) retained $51.29\%$ of relative F1 capacity ($0.2724$ F1, $0.2587$ est. $\text{mAP}_{50}$), while Stage 5 Copart residuals showed 129 severe underpredictions versus 15 severe overpredictions beyond the 95th percentile threshold ($\$14{,}486.13$), driven by concealed powertrain damage, frame rail realignment, and behind-bumper ADAS sensors.

| Stage / Audit | Observed Failure / Metric | Root Cause & Mitigation |
| :--- | :--- | :--- |
| Stage 1 (YOLO) | Recall $28.4\%$ on $<32^2\text{px}$ boxes; $14.2\%$ specular FP | FPN downsampling; wet paint reflections. Mitigate via $1024\text{px}$ / SAHI tiling. |
| Stage 2 (EffNet) | $4.1\%$ dent/scratch & $2.8\%$ crack/scratch swaps | Continuous abrasion-indent transition; use multi-label heads. |
| Stage 3 (Panel) | $12.3\%$ fender/bumper & $9.1\%$ door/quarter boundary shifts | Seam geometry overlap; mitigate via lightweight panel keypoints. |
| Stage 4 (Severity) | $32.1\%$ moderate/severe borderline errors ($62.04\%$ Acc.) | Subjective labeling threshold; adopt ordinal cumulative link loss. |
| Stage 5 (Cost) | $129$ severe underpred. vs. $15$ overpred. ($>\$14{,}486.13$) | Unseen unibody rails, ADAS radar/lidar, concealed powertrain failure. |
| Phase 11 (VeHIDE) | $0.2724$ F1 ($51.29\%$ retention), Est. $\text{mAP}_{50}=0.2587$ | Capture viewpoint/rubric domain shift; domain-adaptive fine-tuning. |

---

## 6. Discussion, Limitations, and Future Work

1. **Salvage Bias & Proxy Bridge Constraints:** Copart inventory is $91.27\%$ salvage/non-clear titles, skewing USD predictions upward toward major insurance losses; furthermore, lacking Copart images, Stage 5 visual features during training were parametrically simulated from adjuster triage fields. Mode B (`PartCatalogCostEstimator`) offsets both limitations for routine external retail repairs in India.
2. **External-Only Visual Observability:** Surface images cannot reveal hidden frame rail bending, transmission fractures, or ADAS radar damage, driving the 8.6× underprediction asymmetry in severe Copart claims.
3. **Future Roadmap:** Priorities include curating paired multi-angle workshop image-invoice datasets, applying ordinal regression losses in Stage 4, expanding CarDekho direct entries for `roof` and `quarter_panel`, and incorporating 360-degree multi-view alignment [3].

---

## 7. Conclusion

This work presented an interpretable, five-stage vision-actuarial pipeline and dual-mode pricing backend addressing critical visual-to-economic, part-annotation, and calibration gaps in automated car damage appraisal. By integrating class-weighted YOLOv8n detection ($0.6494$ $\text{mAP}_{50}$), context-padded EfficientNet-B0 refinement ($94.13\%$ accuracy), zero-annotation 10-panel ontology reasoning with HSV taillight disambiguation ($87.33\%$ validated accuracy), and log-space gradient boosting with $90\%$ quantile prediction intervals ($\text{MAE}=\$4{,}701.78$, $86.62\%$ empirical coverage), the framework cuts estimation error by $31.64\%$ against visual-only proxies while seamlessly delivering grounded 2,525-part Indian OEM repair quotes.

---

## References

[1] X. Wang, W. Li, and Z. Wu, "CarDD: A New Dataset for Vision-Based Car Damage Detection," *IEEE Trans. Intell. Transp. Syst.*, vol. 24, no. 7, pp. 7202–7214, Jul. 2023, doi: `10.1109/TITS.2023.3258480`.  
[2] Y. Ma et al., "A System for Automated Vehicle Damage Localization and Severity Estimation Using Deep Learning," *IEEE Trans. Intell. Transp. Syst.*, vol. 25, no. 6, pp. 5627–5639, Jun. 2024, doi: `10.1109/TITS.2023.3334616`.  
[3] J. Peng, S. Dong, H. Yuan, and X. Zheng, "Car Damage Detection Based on Multi-View Fusion and Alignment: Dataset and Method," *IEEE Trans. Intell. Transp. Syst.*, vol. 26, no. 4, pp. 4717–4730, Apr. 2025, doi: `10.1109/TITS.2025.3542174`.  
[4] R. V. Kulkarni, K. Thopate, F. Khatib, A. Dixit, A. Ingle, and A. Kanathia, "Enhancing Used Car Price Predictions with Machine Learning-Based Damage Detection," in *Proc. 5th IEEE Global Conf. Advancement Technol. (GCAT)*, Karnataka, India, Oct. 2024, pp. 1–7, doi: `10.1109/GCAT62922.2024.10923877`.  
[5] V.-D. Hoang, N. T. Huynh, N. N. D. Tran, K. Le, T.-M.-C. Le, A. Selamat, and H. D. Nguyen, "Powering AI-driven car damage identification based on VeHIDE dataset," *J. Inf. Telecommun.*, vol. 9, no. 1, pp. 24–43, 2025, doi: `10.1080/24751839.2024.2367387`.  
[6] D. Mallios, L. Xiaofei, N. McLaughlin, J. M. Del Rincon, C. Galbraith, and R. Garland, "Vehicle Damage Severity Estimation for Insurance Operations Using In-the-Wild Mobile Images," *IEEE Access*, vol. 11, pp. 78644–78655, 2023, doi: `10.1109/ACCESS.2023.3299223`.  
[7] K. Pasupa, P. Kittiworapanya, N. Hongngern, and K. Woraratpanya, "Evaluation of deep learning algorithms for semantic segmentation of car parts," *Complex Intell. Syst.*, vol. 8, no. 5, pp. 3613–3625, 2022, doi: `10.1007/s40747-021-00397-8`.  
[8] D. Lee, J. Lee, and E. Park, "Automated vehicle damage classification using the three-quarter view car damage dataset and deep learning approaches," *Heliyon*, vol. 10, no. 14, Art. e34016, Jul. 2024, doi: `10.1016/j.heliyon.2024.e34016`.  
[9] S. K. Aithal S., K. C. Nackathaya, D. Poojary, G. Bhandary, and A. Acharya, "Automated Vehicle Damage Detection and Repair Cost Estimation Using Deep Learning," in *Proc. 2nd IEEE Int. Conf. Sustain. Comput. Smart Syst. (ICSCSS)*, Coimbatore, India, 2024, pp. 1480–1484, doi: `10.1109/ICSCSS60660.2024.10625107`.  
[10] N. Dhieb, H. Ghazzai, H. Besbes, and Y. Massoud, "A Very Deep Transfer Learning Model for Vehicle Damage Detection and Localization," in *Proc. 31st Int. Conf. Microelectron. (ICM)*, 2019, pp. 158–161, doi: `10.1109/ICM48031.2019.9021687`.  
[11] G. Jocher, A. Chaurasia, and J. Qiu, *Ultralytics YOLOv8*, v8.0.0, 2023. Available: https://github.com/ultralytics/ultralytics  
[12] M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 6105–6114.  
[13] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.  
[14] G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 30, 2017, pp. 3149–3157.  
[15] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD)*, 2016, pp. 785–794, doi: `10.1145/2939672.2939785`.
