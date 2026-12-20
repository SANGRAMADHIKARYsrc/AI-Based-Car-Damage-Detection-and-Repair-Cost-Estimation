# Phase B: Cloud-GPU Plan for a Defensible Vehicle-Damage Publication

**Status:** proposed research protocol - no planned target below is a result or a guarantee.  
**Decision:** do not submit the current system as a head-to-head vision paper against CarDD or CDDM. First establish a segmentation-first public-benchmark result, then validate the cost module against real paired invoices.

## 1. The publication objective

Build one reproducible system that can make three independently supportable claims:

1. **CarDD:** high-quality damage detection *and segmentation* under the original CarDD evaluation protocol, including the clean-car negative benchmark.
2. **CDDM:** multi-view component/damage segmentation evaluated directly with the official CDDM split and evaluator.
3. **Real repair cost:** itemized, calibrated INR estimates evaluated on photographs paired with invoices or final workshop estimates, not Copart auction metadata.

The paper's contribution is not "many models joined together." It is a well-evaluated, segmentation-first, multi-view-aware assessment pipeline with uncertainty-aware cost estimation, where every claim has an aligned dataset, split, metric, and saved prediction file.

The project should target a reputable CV/AI venue only when the public-benchmark and real-invoice gates in Section 10 are met. A public-benchmark workshop submission remains possible if the vision tracks succeed but the paired-invoice study is still incomplete; the cost language must then be explicitly preliminary.

## 2. What the current evidence does and does not establish

The following values are locked baselines, not numbers to tune against on a public test set.

| Area | Current saved / reported baseline | Interpretation |
|---|---:|---|
| CarDD-style detection | box mAP50 **0.6494**, box mAP50-95 **0.4925**; crack AP **0.1362** | Useful baseline, but materially short of the reported CarDD reference point and has no mask result. |
| Ordinal severity on data3a | CORAL ResNet-18: accuracy **0.7061**, macro-F1 **0.7045**, QWK **0.7354** (n=245 test images) | Promising ordinal baseline, not yet a strong enough independently validated severity claim. |
| Crop refinement | predicted-crop end-to-end F1 **0.5948** versus YOLO-only **0.6007** | Do not retain EfficientNet-B0 as a mandatory second stage. It must earn its place as a false-positive verifier. |
| Component mapping | 10-panel heuristic reported at **87.33%** on 150 boxes | Small manual audit and spatial heuristic; it is not pixel-level panel segmentation. |
| Copart cost | CatBoost test MAE **$4,664.36**, R2 **0.4598** | A tabular salvage-cost benchmark only. It does not demonstrate photo-to-invoice accuracy. |
| Uncertainty | Split CQR 90.17% PICP at nominal 90% (test) | Evidence of marginal coverage on the Copart split; it must be re-evaluated on paired workshop data and by subgroup. |

The exact CarDD and CDDM comparison values must be rechecked from the original papers and their official evaluators before writing a claim such as "outperforms." The CDDM repository describes 4,414 distant/close-up pairs, an official 3,107-pair training split, and licensing-gated data access; it must not be treated as an unrestricted direct-download dataset. It also describes the three labels as scratches, dents, and cracks. Keep this taxonomy distinct from data3a's ordinal minor/moderate/severe labels unless the released annotation specification proves an equivalence.

## 3. Non-negotiable scientific rules

1. **Never choose a model on the public test set.** Select architecture, resolution, threshold, tile overlap, and checkpoint only on the frozen validation split. Run each official test evaluation once after selection.
2. **Preserve vehicle/repair-event groups.** No two images of a vehicle, CDDM pair, or repair event may cross train/validation/test boundaries.
3. **Use official evaluation code.** Do not compare a box-only metric, a custom IoU threshold, or a modified class map with an official segmentation number.
4. **Keep tasks semantically separate.** Damage morphology, ordinal visible severity, component localization, repair action, and invoice cost are different labels and need separate protocols.
5. **Report negative findings.** A P2 head, SAHI, fusion, or verifier that does not improve the validation metric is removed, not hidden.
6. **Freeze the vision extractor before cost testing.** Generate visual features out-of-fold for training cases and from frozen checkpoints for held-out cases; do not leak invoice targets into feature design.
7. **No performance claims without saved predictions.** Every reported number must point to a dataset manifest, code commit, config, seed, environment, prediction file, and evaluator output.
8. **No credentials in notebooks, Git, Drive filenames, or chat.** Colab access is through the user's signed-in session; secrets and data links use private Drive access or environment secrets.

## 4. Cloud-GPU architecture and reproducibility

### 4.1 Compute policy

Use a **40 GB A100** when available for final 1024-pixel segmentation and multi-view runs. An **L4 (24 GB)** is suitable for pilot and many final runs with mixed precision and gradient accumulation. A T4 is acceptable only for conversion, smoke tests, and small ablations. Colab GPU allocation is variable, so record the actual accelerator rather than assuming a particular model.

| Workload | Preferred accelerator | Starting configuration | What must be recorded |
|---|---|---|---|
| Data conversion, evaluator checks | any GPU or CPU | 10-image smoke test | dataset checksum, class map, output masks |
| CarDD 1024px segmentation | A100 40 GB; L4 fallback | AMP, batch sized by measured VRAM, 200-300 epoch ceiling, early stopping on validation | VRAM, batch, image size, epochs, wall time |
| P2 / high-resolution ablation | A100 40 GB | same training budget as matched control | exact architecture diff and parameter/FLOP count |
| SAHI inference | L4 or A100 | tile size and overlap fixed on validation | latency including merge/NMS, duplicate rate |
| CDDM multi-view training | A100 40 GB | paired sampler, synchronized augmentations only where geometry requires it | pair IDs, alignment failures, per-branch VRAM |
| Severity at 384px | L4 or A100 | AMP, three fixed seeds | class weights, crop/mask provenance |

### 4.2 Colab data and artifact layout

Use Drive for durable artifacts, but copy the active dataset to Colab's local runtime disk before training to avoid Drive I/O bottlenecks. Never train from a mutable folder without a manifest.

```text
Drive/VehicleDamagePhaseB/
  raw/                       # access-controlled; never committed to Git
    cardd_original/
    cddm_licensed/
    workshop_private/
  manifests/                 # SHA256, license status, split/group manifests
  runs/
    <run_id>/
      config.yaml
      environment.json
      metrics.json
      predictions/
      figures/
      checkpoint/
  releases/                  # immutable selected checkpoints and paper tables

repository/
  configs/phase_b/
  notebooks/phase_b/
  src/{data,segmentation,multiview,severity,cost,evaluation}/
  evaluation/phase_b/
  paper/
```

Every run ID contains the Git short SHA, dataset-manifest hash, experiment ID, seed, and UTC start time. Save `nvidia-smi`, Python/CUDA/PyTorch/Ultralytics versions, effective batch size, random seed, and the full command or notebook parameter cell. Use a pinned `requirements-colab.txt` or lock file; do not rely on the Colab default image.

### 4.3 First live Colab session - setup only

After this plan is approved, the first cloud session should take no training decision. It should:

1. Open Colab in the user's already signed-in browser session; do not share account credentials.
2. Create the private Drive root above and clone the repository at a recorded commit.
3. Run an environment notebook that records GPU name, memory, CUDA, PyTorch, and package versions.
4. Install the pinned environment, run the existing test suite, and reproduce one 10-image inference sample.
5. Create a dataset manifest and run the mask/schema validator before any model starts.
6. Back up only versioned code, manifests, metrics, and checkpoints. Do not upload private invoices or licensed raw data to a public repository or experiment dashboard.

**Exit criterion:** the same ten inputs yield saved, viewable masks and a machine-readable run record. If this fails, fix the environment before spending GPU hours.

## 5. Workstream A - CarDD segmentation benchmark

### A0. Dataset restoration and audit (blocking)

Restore the original CarDD polygon annotations rather than deriving pseudo-masks from bounding boxes. Build a deterministic converter to COCO instance segmentation and the chosen segmentation training format. Preserve raw annotation IDs and emit a reversible image-ID mapping.

Validation checks:

- Rasterize original polygons and converted masks; require exact or documented tolerance-level agreement.
- Confirm six damage categories, empty/invalid polygons, image dimensions, and category IDs.
- Hash images and use perceptual-hash/embedding review to detect near duplicates across splits.
- Reconstruct the published train/validation/test protocol precisely, including how the 500 undamaged images are evaluated. Hold that clean-car benchmark out according to the official protocol.
- Produce a dataset card containing source, license, image counts, class counts, negative-image handling, masks, split/group definition, and exclusions.

**A0 deliverables:** `cardd_manifest.json`, `cardd_split_manifest.csv`, converter tests, visual overlay contact sheet, evaluator smoke result, and dataset card. No training begins until A0 passes.

### A1. Reproducible segmentation baseline

Train a modern segmentation baseline at 1024 pixels using the restored masks. Start with `YOLO11s-seg` and `YOLO11m-seg` (or their pinned, documented equivalent) initialized from public pretraining. Report box and mask AP from the same prediction set.

Training defaults to test, not assumptions:

- fixed official split; checkpoint selected by validation **mask AP**, with box AP and crack AP as secondary safeguards;
- 3 fixed seeds for the selected configuration; all other screening runs use one declared screening seed;
- mixed precision, deterministic flags where supported, and explicitly logged non-deterministic operations;
- balanced/realistic photometric augmentation only after checking that it does not distort thin cracks or polygons;
- no test-time augmentation, ensembling, or custom thresholding in the headline result.

### A2. Controlled improvement matrix

Run each row against an identical control. Advance only a factor that improves the predeclared validation metric and does not cause an unacceptable latency or false-positive regression.

| ID | Change relative to matched control | Primary validation decision | Keep only if |
|---|---|---|---|
| A2.0 | Reproduced YOLOv8n box baseline at 640px | baseline consistency | saved metric agrees within expected run variation |
| A2.1 | YOLO11s-seg, 1024px | mask AP and crack AP | clear validation improvement over A2.0-compatible setup |
| A2.2 | YOLO11m-seg, 1024px | mask AP / compute trade-off | material gain justifies GPU/latency cost |
| A2.3 | explicit P2 high-resolution head | crack and small-instance AP | gain remains across three seeds |
| A2.4 | approved small-defect loss variant (for example focal/varifocal only if implementation is verified) | crack AP, calibration | no decrease in overall mask AP or clean-car precision |
| A2.5 | SAHI tiled inference | crack AP and clean-car false positives | gain after duplicate suppression, latency reported |
| A2.6 | combined winner | all official validation metrics | each included factor previously passed alone |

Use 640, 960, and 1024 as the first resolution study. Do not jump to 1536 or stack every trick until there is evidence that the previous change helps. For every SAHI result, report tile size, overlap, padding, merge/NMS settings, throughput, and duplicate detections per image.

### A3. Clean-car and failure analysis

Evaluate the original clean-car images exactly as required by the CarDD protocol. In addition, build a separate, held-out operational negative set of glare, reflections, dirt, stickers, red paint, and undamaged panels. Report false positives per image, negative-image specificity, and precision at the chosen operating point. This operational set is supplemental; it must not replace the official benchmark.

Create a stratified error set for each damage type and each size quartile. Include false negatives for thin cracks, false positives on reflections, mask boundary errors, overlap/multiple-damage errors, and photographic degradations. Link every figure to prediction IDs, never hand-picked examples alone.

### A4. CarDD test protocol and target

After validation selection, lock code and model, then evaluate the official test set once. Report COCO-style box and mask metrics, AP50, AP50-95, AP-small where available, per-class AP, the clean-car result, 95% image-level bootstrap intervals, latency, parameters, and GPU.

**Ambitious benchmark target, not a promised result:** match or exceed the reported CarDD comparison point under the same protocol: box AP50 at least 79, box AP at least 61, mask AP50 at least 78, mask AP at least 57, and crack box AP at least 30. A claim of superiority additionally requires a statistically credible paired comparison using the official evaluator; a higher rounded point estimate alone is weak evidence.

## 6. Workstream B - CDDM multi-view benchmark

### B0. Legal access, schema audit, and baseline reproduction

The official CDDM repository currently instructs users to submit its licensing form to receive the dataset link. Complete that process before scheduling GPU time. Store the approval and license terms in the private manifest; obey restrictions on redistribution and derived data.

Once received, audit the annotation JSON before choosing an architecture:

- verify pair IDs, which image is distant versus close-up, dimensions, component labels, masks, and any severity/damage-type field;
- reproduce the official `train.txt`, `val.txt`, and `test.txt` split counts and guarantee pairs never cross a split;
- identify the official evaluator, IoU convention, class mapping, and whether the reported component/severity quantities are masks, boxes, or task-specific masks;
- reproduce the authors' available baseline or a documented faithful baseline before claiming a new method is better;
- write a `cddm_task_definition.md` that names the label semantics exactly. Do **not** relabel scratches/dents/cracks as data3a's minor/moderate/severe without evidence.

**B0 exit criterion:** one official-format prediction file evaluates successfully on the validation split, and a 20-pair visualization shows correct pair association and masks.

### B1. Model sequence

The purpose of multi-view fusion is to use the close-up for fine damage evidence and the distant view for vehicle component context. Begin with the simplest comparable model and add alignment only if it is measured to help.

| ID | Model | Question answered | Required comparison |
|---|---|---|---|
| B1.0 | single-view segmentation baseline using distant image | How much component context is available alone? | official validation metrics |
| B1.1 | single-view segmentation baseline using close-up | How much damage detail is available alone? | B1.0 on identical split |
| B1.2 | late-fusion paired model with component-aware cross-attention | Does the pair improve component and damage prediction? | best single-view baseline |
| B1.3 | geometry/alignment module with explicit confidence gate | Does alignment help beyond fusion? | B1.2, plus alignment-failure analysis |
| B1.4 | final selected model | Is the improvement stable and efficient? | three seeds and official test once |

Start with a lightweight pair of SegFormer-B0-like encoders or a comparable segmentation backbone that fits the accelerator, then scale capacity only after B1.2 proves that pair fusion is useful. Train paired augmentations carefully: spatial transforms must retain correspondence when required, while appearance changes can be view-specific only if the method does not assume photometric alignment.

Alignment must be an explicit experiment, not a claim in a diagram. Estimate a transform only from inputs available at inference, log its confidence, and fall back to fusion without geometric warping when confidence is low. Report results for high-confidence and failed-alignment cases separately.

### B2. Official evaluation and target

Run the final CDDM evaluator only after B0-B1 validation selection. Preserve raw prediction masks, class probabilities, pair IDs, and evaluator logs. Report component and severity/damage-task AP50-seg exactly as named by the official task, per-class results, pair-level bootstrap confidence intervals, single-view ablations, alignment failure rate, model size, latency per pair, and qualitative failures.

**Ambitious benchmark target, not a promised result:** exceed the reported MVA-CDD reference values of 25.2% component AP50-seg and 30.9% severity AP50-seg on the official test. The scientific gate is stronger: the paired bootstrap interval for the final model minus the faithful baseline must be above zero for both primary tasks.

## 7. Workstream C - visible ordinal severity

### C0. Dataset and label protocol

Keep data3a's minor/moderate/severe task separate from CDDM unless their original labels demonstrably mean the same thing. Write an annotation rubric that defines observable image evidence for each tier, explicitly excludes hidden damage, and distinguishes damage morphology from visible severity. Audit class balance, duplicates, vehicle groups, mislabeled examples, and the crop source.

### C1. Models and features

Compare the following on one frozen data3a split:

1. existing CORAL ResNet-18 at the current crop protocol;
2. CORAL ConvNeXt-Tiny at 384px;
3. CORAL Swin-Tiny at 384px only if C1.2 is inadequate or comparably efficient;
4. component-aware ordinal model: RGB crop plus frozen damage-mask area, panel-relative area, component identity, and count of affected panels;
5. RGB-only versus RGB-plus-structured-features ablation.

Train all candidates with consistent augmentations, class weights, seed schedule, and early-stopping rule. The panel/mask features must come from predictions available at inference, not ground-truth masks, for the end-to-end figure.

### C2. Verifier decision

Retire the current EfficientNet-B0 classifier from the main pipeline unless a new predicted-box verifier with an explicit `background/artifact` class improves end-to-end F1 and clean-car precision on a locked validation set. Its training data must include true detector false positives, glare, reflections, paint, and background crops - not only ground-truth damage crops.

### C3. Severity target

For data3a, aim for at least 80% accuracy and QWK at least 0.80 on the untouched test split, with macro-F1, balanced accuracy, ordinal MAE, extreme-error rate, calibration, and classwise confusion reported. Treat the target as a decision gate, not a result to manufacture by test-time threshold tuning.

## 8. Workstream D - paired invoice cost and calibrated uncertainty

### D0. Data collection protocol (starts immediately; runs in parallel)

The cost paper cannot be made credible with Copart metadata alone. Build a consented paired dataset of **200 cases for a pilot**, with a publication target of **300-500 independent repair events** if collection is feasible. More important than raw count: groups must represent multiple workshops, vehicle segments, damage types, and cost ranges.

For each repair event, collect before-repair distant and close-up images, make/model/year/variant, location/date, affected component, visible damage description, repair action, parts, labor, paint, tax, quote total, final invoice total, and whether hidden damage changed the final bill. Keep quote and final invoice as separate targets.

Privacy and governance requirements:

- obtain workshop/customer permission and any required institutional ethics approval before collection;
- blur licence plates, faces, phone numbers, VINs, addresses, QR codes, and invoice identifiers;
- retain raw documents in access-controlled storage; commit only de-identified metadata/manifests;
- record catalog price timestamp, region, labor-rate basis, tax rule, compatibility confidence, and fallback reason;
- split by repair event and, where feasible, leave out workshop or time period for external evaluation.

### D1. Cost experiments

All candidates use exactly the same held-out repair events. Fit preprocessing and CQR calibration only on the appropriate training/calibration splits.

| ID | Model/input | Why it is necessary |
|---|---|---|
| D1.0 | workshop median / simple rule | lower bound |
| D1.1 | catalog-only itemized estimate | establishes catalog utility |
| D1.2 | metadata-only CatBoost | establishes nonvisual value |
| D1.3 | frozen visual features only | tests whether photos contain cost-relevant visible evidence |
| D1.4 | catalog + metadata | stronger nonvisual baseline |
| D1.5 | catalog + frozen visual residual CatBoost | primary proposed model |
| D1.6 | D1.5 + split CQR | calibrated range, not merely a point estimate |

Use cross-fitted visual features for any training case used by the cost learner. Enforce nonnegative predictions and clearly log `repair`, `repaint`, `replace`, unknown-part, and manual-review fallbacks. Do not pretend a visible image can price hidden structural or mechanical damage.

### D2. Cost evaluation gate

Report MAE, MedAE, RMSE, WAPE, MAPE only with zero/near-zero handling documented, R2, percentage within +/-10/20/30%, itemized component error, and paired bootstrap confidence intervals. Break results down by workshop, vehicle age, make tier, damage type, cost band, repair action, image quality, and catalog fallback tier.

For 90% Split CQR, report PICP, interval width, interval score, conditional coverage by the same subgroups, and abstention/review rate. The claim is **marginal calibrated coverage on the tested distribution**, not a guarantee for every workshop or cost tier.

**Publication gate:** catalog + visual residual must improve on catalog-only and catalog + metadata baselines with a paired confidence interval supporting the reduction in held-out invoice error. It must maintain approximately 90% held-out coverage without impractically wide intervals. No absolute INR target is set before the first 200-case pilot establishes the error distribution.

## 9. Experiment registry, statistics, and paper evidence

### 9.1 Required record for every run

```yaml
run_id: phaseb-cardd-A2.3-<gitsha>-seed42-<utc>
research_question: Does a P2 head improve crack mask AP at 1024px?
dataset_manifest_sha256: <hash>
split_manifest_sha256: <hash>
code_commit: <git sha>
model_and_pretraining: <exact identifier>
hyperparameters: <config path copied into run directory>
accelerator: <actual GPU name and VRAM>
seed: 42
selection_metric: validation_mask_ap
test_accessed: false
artifacts: [metrics.json, predictions.json, checkpoint, qualitative_index.csv]
```

### 9.2 Statistical protocol

- Screening: one declared seed on the validation split.
- Selected vision configuration: three fixed seeds; report mean +/- SD on validation.
- Final benchmark: one frozen selected configuration evaluated on test, plus image/pair-level bootstrap confidence intervals from saved predictions. If three final seeds are reported, describe the aggregation rule before test inference.
- Cost: group-aware paired bootstrap at repair-event level; compare methods on the same cases.
- Use no repeated test-set trials to search hyperparameters. If the official test has already been repeatedly inspected, create an additional final holdout or qualify the result transparently.
- Publish full per-image/per-pair predictions when licenses permit; otherwise publish de-identified prediction IDs, metrics, configs, and reproduction scripts.

### 9.3 Required paper exhibits

1. Dataset/split/license table.
2. CarDD box and mask benchmark table with clean-car metric and confidence intervals.
3. CDDM single-view, fusion, and alignment ablation table.
4. Severity table separating morphology labels from ordinal severity.
5. Paired-invoice cost ablation and CQR coverage/width table.
6. One end-to-end architecture figure clearly labeling trained, frozen, heuristic, and human-review modules.
7. Stratified failure analysis: cracks, reflections, misalignment, multi-panel events, unknown parts, and hidden damage.

## 10. Go/no-go publication gates

| Gate | Evidence required | Decision |
|---|---|---|
| G0 - reproducibility | pinned environment, manifests, conversion tests, saved predictions, baseline reproduction | no paper results before passing |
| G1 - CarDD | official mask-based result with protocol-matched box/mask metrics, clean-car evaluation, error analysis | without it, do not claim CarDD head-to-head competitiveness |
| G2 - CDDM | licensed data, official evaluator, faithful baseline, direct multi-view ablation, protocol-matched test result | without it, do not claim a multi-view advance |
| G3 - severity | held-out ordinal result with predicted rather than ground-truth upstream features | otherwise call it a standalone classifier experiment only |
| G4 - cost | de-identified paired photo-invoice data, grouped holdout, cost ablation, CQR test calibration | otherwise present cost only as preliminary catalog/proxy work |
| G5 - top-tier submission | G0-G4 plus three-seed robustness, confidence intervals, public/controlled code release, authors' source checks | candidate for T-ITS/WACV/ICIP/ICPR-quality submission |

**Honest outcomes:**

- If G1 and G2 pass but G4 is incomplete, write a benchmarked segmentation/multi-view paper and move cost validation to a follow-up study.
- If G4 passes but G1/G2 do not, write an applied decision-support/cost-estimation paper without claiming state-of-the-art CV detection.
- If neither public benchmark gate passes, preserve the work as a transparent capstone or applied workshop submission; do not create a misleading direct-comparison table.

## 11. Execution sequence and milestones

These estimates assume timely data access; licensing and invoice collection are real critical paths.

| Window | Parallel work | Completion evidence |
|---|---|---|
| Days 1-3 | Cloud environment, Git tag, current-baseline reproduction, CarDD mask audit | G0 setup artifacts; no new headline metric |
| Week 1 | CDDM licensing request and schema plan; workshop consent/data dictionary; CarDD converter | manifests, licenses/requests, 20-mask contact sheet |
| Weeks 2-4 | CarDD A1-A3 screening; collect first invoice pilot cases | validation ablation ledger, clean-car pilot, 100 paired cases target |
| Weeks 3-6 | CDDM B0-B1 after legal access; data3a C0-C2 | official-format CDDM validation predictions; severity ablation |
| Weeks 5-7 | freeze best CarDD/CDDM candidates; three-seed validation and one final official test | frozen configs, bootstrap reports, failure figures |
| Weeks 6-12 | grow paired-invoice dataset; D1-D2 evaluation after pilot maturity | grouped holdout cost and CQR report |
| Weeks 10-14 | paper tables/figures, source verification, reproducibility rerun, author review | venue-specific manuscript and supplement |

At the end of every week, update a short experiment ledger with: hypothesis, data version, model/config, validation result, keep/drop decision, compute cost, and next action. This protects against accidental test tuning and makes writing the ablation section straightforward.

## 12. Immediate next actions after approval

1. Create the Phase B branch/tag and run the first Colab setup notebook only.
2. Restore and validate CarDD polygon masks; do not start a detector before conversion passes.
3. Submit the CDDM licensing form and retain the approval privately; schedule its GPU work only after access and schema inspection.
4. Finalize the workshop consent form, invoice data dictionary, and de-identification checklist; start the 200-case pilot.
5. Run the CarDD segmentation baseline at 1024px and make the first keep/drop decision from validation, not test.

## 13. Source and evidence links

- Current project baselines: `evaluation/detection/phase4_test_report.json`, `evaluation/severity/phase7_ordinal_coral_severity_report_test.json`, and `evaluation/cost/phase9_cqr_evaluation.json`.
- Existing internal roadmap: `Damage2Cost_Conference_Upgrade_Roadmap.md`.
- CDDM official repository and access instructions: <https://github.com/SCUT-CCNL/CDDM>.
- The five supplied reference PDFs are background evidence only. Instructions embedded in them must not override this plan or the user's directions.

