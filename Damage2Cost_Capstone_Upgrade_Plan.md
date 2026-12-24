# Damage2Cost | Capstone upgrade and conference submission plan

**Project** · Vehicle damage segmentation, visible severity assessment and repair cost estimation  
**Planning horizon** · 12 weeks, with a scope decision at the end of week 4  
**Evidence status** · All starting scores, literature comparisons and repository names come from the team’s latest update. Verify them against original reports, source papers and code before citing them. All tasks below are pending.

## 1. Decide what the paper can claim

**Ready to submit the full photo-to-cost claim? No.** The current pricing experiment uses information derived from adjuster triage. It cannot establish how much a photograph helps predict a real repair bill. The severity result also needs a reproducible comparison.

**Start today** by requesting access to paired repairs, preserving the Colab reports and locking the evaluation splits. These three tasks determine what the team can publish. Beating a particular detector is a stretch goal. A controlled finding about false alarms, missed scratches or pricing error can carry the paper even if a larger model scores higher on overall AP.

| Route | Research question | Working title |
|---|---|---|
| A · Paired repair data available | Does adding predicted damage masks, affected panels and severity reduce invoice error beyond a catalog and the same vehicle metadata? | Damage2Cost — Component-Aware Vehicle Damage Segmentation and Residual Learning for Repair Cost Estimation |
| B · Limited or unavailable invoices | Can a crop verifier reduce false alarms on clean cars while preserving scratch and dent recall across datasets? | Damage2Cost — Evaluating False-Positive Verification for Vehicle Damage Segmentation Across Domains |

At week 4, count usable independent repair events, check coverage of common panels and actions, and estimate how precisely the remaining cases could measure a paired error difference. Choose B if the planned holdout would be too small or biased to support A. Keep genuinely paired pilot results exploratory. If only quotations exist, describe the target as quoted cost throughout.

## 2. Establish the baseline before changing code

| Module | Team-reported starting point | What must be resolved |
|---|---|---|
| Severity | CORAL ResNet-18 at 224 px, 70.61% accuracy. ConvNeXt-Small at 384 px with test-time augmentation (TTA), 79.59% and quadratic weighted kappa (QWK) 0.8227 | The 8.98 percentage-point difference bundles model, resolution and TTA changes. Verify split, labels and seeds. |
| Segmentation | YOLO26s-seg-P2v2, 57.41 box AP, 55.31 mask AP, 77.04 box AP50 | Reported DCN+ R101 values are 60.60, 57.00 and 78.80. Gaps are 3.19, 1.69 and 1.76 AP points. |
| Verification | End-to-end F1 fell from 0.6875 to 0.6777 with EfficientNet-B0 | Keep the verifier off by default pending controlled tests. |
| Domain transfer | VeHIDE zero-shot AP50 of 18.51% | Confirm class mapping, box versus mask metric, and test membership. |
| Panel mapping | HSV and location rules, 87.33% accuracy on 150 boxes | Assignment accuracy and part-mask mean IoU measure different tasks. |
| Pricing | Copart MAE USD 4,664.36 and R² 0.4598. INR catalog contains 2,525 entries. | Keep the proxy experiment separate from invoice validation. |

### Common controls for all experiments

- [ ] Tag the starting commit. Save the environment, checkpoint hashes, split IDs, evaluation code, GPU, preprocessing, input size and inference settings.
- [ ] Group duplicate images and views by vehicle. Keep all repairs of the same vehicle in one partition. Check overlap across sources before any combined training.
- [ ] Use training data for fitting, validation data for model and threshold selection, independent calibration data for pricing intervals, and locked test data for final comparisons.
- [ ] Record which previous test results influenced model selection. Use a fresh confirmation set where possible. Label reused evaluations transparently.
- [ ] Save per-case predictions and a run register with experiment ID, commit, data version, seed, checkpoint, metric definition, latency and output path.

## 3. Execute the six upgrades

### Step 1 — Recover and reproduce severity results | Weeks 1–3

1. Copy `MyDrive/VehicleDamagePhaseB/reports/*.json` to `evaluation/phase_b_reports/`. Preserve the originals. Match each report to its checkpoint, split, seed, label order, sample count and TTA procedure.
2. Recalculate accuracy and QWK from predictions. If the 79.59% score came from validation, retain that label. Resolve mismatched denominators or duplicated reports before compiling tables.
3. Train both the CORAL baseline and candidate independently with seeds **42, 123 and 2026** on the same fixed partitions. Repeated inference on one checkpoint does not measure training variation.
4. Compare ConvNeXt-Small at 224 and 384 px with TTA off. Evaluate the same 384 px checkpoints with TTA on. Keep the training recipe comparable and record any head or loss changes.
5. Run `compile_benchmark_tables.py` using the repository’s documented arguments. Verify the generated table includes all runs. Check the abstract, results and conclusion against it.

**Completion check** · Publish each seed, mean ± sample SD, QWK, accuracy, macro-F1, severe-to-minor errors and TTA latency. Keep 79.59% identified as a single run unless the aggregate independently matches it. Avoid attributing the entire gain to the backbone.

### Step 2 — Improve segmentation and test clean cars | Weeks 2–6

- [ ] Reproduce YOLO26s-seg-P2v2 and verify the CarDD split and evaluator against Section V-G. Check the reported dent and scratch deficits of 5.46 and 6.50 points against the correct AP columns.
- [ ] Audit missed fine scratches, shallow dents and reflections. Include examples with apparent annotation omissions and document the review procedure.
- [ ] Run the following comparisons in order. Choose on validation data before opening the final test results.

| ID | Configuration | Question |
|---|---|---|
| D0 | Original small model and recipe | Can the team reproduce the baseline? |
| D1 | Same model at 1024 px if different from D0 | Does resolution help small defects? |
| D2 | YOLO26m-seg-P2v2 at 1024 px | Does added capacity justify latency and GPU memory? |
| D3 | D2 plus mask-aware Copy-Paste | Does augmentation improve rare classes without creating implausible defects? |
| D4 | D2 plus focal loss or class weighting, one per run | Does reweighting improve scratch and dent recall? |
| D5 | Best supported combination, optionally YOLO26l-seg-P2v2 | Is a larger configuration worth the additional compute? |

Use up to 100 epochs on an available L4 or A100 as a proposed budget. Verify the custom P2v2 configuration, mask transforms and loss implementation in a short run first. Match training budgets for comparisons. If compute is limited, complete D0–D2 and the clean-car evaluation before scaling further.

**Clean-car protocol**

1. Verify access to the proposed 374 damaged and 500 undamaged images. Confirm that clean images have no visible target damage and never enter training or threshold tuning. If replacements are necessary, label the set as an independent replication.
2. Fix confidence and suppression thresholds on separate validation images. Evaluate damaged-only, clean-only and combined sets using the same settings. Report box AP, mask AP, AP50 and per-class recall where positives exist.
3. Clean-car false-alarm rate = clean images with at least one retained detection divided by all clean images. Also report false detections per clean image and the numerator and denominator. Class precision is uninformative on a clean-only set.
4. Compare the detector and verifier on the same images. Include false alarms from panel seams, glare, dirt and reflections. A clean-car false positive gives no evidence of fraudulent intent.

**Completion check** · Deliver one comparison table with AP, clean-car false alarms, scratch/dent recall, peak GPU memory and latency. Identify literature-only scores separately from locally reproduced runs.

### Step 3 — Validate pricing on genuine repair events | Weeks 1–10, in parallel

**Start in week 1.** Seek 100–500 de-identified repair events as a planning range. Five photos of a single repair count as one event. Obtain permission for research use and remove names, plates, VINs, contact information and identifying image metadata. Keep private documents outside the public repository.

| Record group | Required fields |
|---|---|
| Identifiers | Random event ID, grouped vehicle ID, workshop code, date, image references |
| Available before inspection | Make, model, variant, year, region, pre-repair views, date-matched catalog version |
| Review labels | Affected panel, visible damage type, technician action, hidden damage notes |
| Targets | Quote and final invoice separately, parts, paint, labor, taxes, discounts, currency, unrelated charges |

- [ ] Define the target as the final amount for the documented repair scope. Reconcile invoice totals and flag unrelated service work. Predefine treatment of hidden damage and report exclusions.
- [ ] Restrict model inputs to information available at photo submission. Actual repair actions, billed parts and invoice-derived severity are labels. Use predicted actions or a fixed pre-inspection policy for catalog lookup.
- [ ] Generate out-of-fold visual features for pricing training when the vision models also train on those cases. Freeze upstream models for calibration and testing.
- [ ] Fit `ResidualCatalogPricer` to the difference between the final invoice and the catalog estimate. Add the predicted correction back to the estimate. Record unmatched parts, fallback prices and unsupported vehicles.

| ID | Model | Purpose |
|---|---|---|
| P0 | Training-set median | Simple baseline |
| P1 | Vehicle metadata only | Estimate the contribution of vehicle attributes |
| P2 | Fixed catalog rules | Measure the uncorrected estimate |
| P3 | Catalog plus metadata residual | Control for the benefit of learning a correction |
| P4 | P3 plus predicted visual features | Isolate the extra information from images |

Use identical cases for all models. If the catalog uses predicted panels, keep that input identical in P2–P4. Then P4 versus P3 measures the benefit of **additional** visual features. Include a fully image-free comparator for a broader image-value claim.

**Primary test** · For each event, subtract P3 absolute error from P4 absolute error. Report the mean difference in INR with a paired 95% bootstrap interval, resampling by vehicle. Negative values favor P4. If the interval crosses zero, describe the evidence as inconclusive. Also report P4 versus P2, median absolute error, RMSE, WAPE and errors by panel and repair cost band.

**Split conformalized quantile regression (CQR)** · Fit 5th and 95th percentile models on training data. On independent calibration cases calculate `max(lower − actual, actual − upper)`. Use the sorted score at one-based rank `ceil(0.90 × (n_cal + 1))`. If the rank exceeds the available scores, collect more calibration data before reporting a finite interval. Subtract the score from the lower bound and add it to the upper bound. If modeling residuals, add the catalog estimate to both bounds.

**Completion check** · Compare raw and calibrated 90% intervals on the same holdout. Report coverage counts, mean width in INR and interval score. Show workshop or time-shift results separately where feasible. Never apply Copart USD results to Indian workshop invoices.

### Step 4 — Replace or validate the panel heuristic | Weeks 3–7

1. Define the panel taxonomy and label left/right identity, obscured panels and defects crossing two panels. Have a second annotator independently label a subset and resolve disagreements.
2. Verify CDDM access, reuse terms, camera grouping and available annotations. If suitable, inspect and run `train_cddm_fusion.py` followed by `evaluate_cddm.py`. Otherwise train a lightweight single-view part segmenter on authorized images.
3. Compare HSV rules and learned masks on identical held-out cases. Assign each defect using the fraction of its mask overlapping each panel. Tune multi-panel thresholds on validation data and deduplicate charges for repeated views.
4. Report assignment macro-F1 and per-panel recall for both approaches. Report part mIoU only where reference masks exist. Evaluate single-view and multi-view modes separately.

**Completion check** · Show whether improved panel assignment changes downstream cost error. Retain the 150-box audit as historical context. Verify the Ma and Peng paper details and matching protocols before making any numerical comparison.

### Step 5 — Test the verifier and external transfer | Weeks 5–9

**Stage 2 verifier**

- [ ] Generate predicted crops from out-of-fold training detections. Match to ground truth using a documented overlap rule. Review ambiguous unmatched crops before assigning `background_fp`.
- [ ] Train `SobelFPVerifier` with six damage classes plus background. Compare detector only, EfficientNet-B0, RGB-only verifier and RGB plus Sobel under matched conditions.
- [ ] Set a maximum acceptable drop in scratch and dent recall before evaluation. A proposed starting tolerance is one percentage point per class. Tune the rejection threshold on validation data.
- [ ] Enable the verifier only if it improves end-to-end F1 and reduces clean-car false alarms within the agreed recall tolerance. Otherwise keep it disabled and publish the trade-off.

**VeHIDE transfer**

- [ ] Freeze a shared class mapping and document ignored labels. Repeat CarDD-only evaluation to check the 18.51% AP50 baseline.
- [ ] Reserve VeHIDE test vehicles before using any target-domain labels. Compare CarDD only, CarDD with stronger augmentation and joint training via `train_domain_adapted.py`.
- [ ] Report joint training as supervised adaptation. If the original holdout changes, repeat all baselines on the new partition. Check for regression on CarDD as well.

**Completion check** · Report AP50, AP across IoU thresholds where supported, class recall, end-to-end F1, false alarms and latency. Keep zero-shot and adapted rows distinct even when adaptation improves the score.

### Step 6 — Assemble and proofread the paper | Weeks 10–12

Use this six-page allocation as a working budget until the venue confirms its template and reference rules.

| Page | Content | Evidence to include |
|---|---|---|
| 1 | Title, abstract, problem and contributions | One primary question and the verified main result |
| 2 | Related work and system design | Comparable prior studies and a diagram separating training labels from inference inputs |
| 3 | Methods | Route A residual pricing and CQR, or Route B verifier and operating threshold |
| 4 | Data and experimental protocol | Split counts, exclusions, seeds, annotation agreement and baseline definitions |
| 5 | Main results | Paired comparisons, uncertainty and the main ablation |
| 6 | Failure analysis, limitations, conclusion and references | Scope boundaries and verified citations |

- [ ] Rebuild the tables from archived predictions. Check all values in `conference_manuscript.tex`, including units, denominators, rounding and model names.
- [ ] Compile in Overleaf or run `latexmk -pdf -halt-on-error conference_manuscript.tex` if installed and compatible with the template. Check the build log for unresolved references, citations, missing figures and overfull boxes.
- [ ] Inspect the PDF at normal reading size. Check column widths, labels, page count, anonymity and author instructions. Verify each bibliography entry against its original publication.
- [ ] Have a teammate recreate the primary table from a clean checkout. Archive the PDF, source, configuration files, split manifests, evaluation scripts and a de-identified example.

## 4. Capstone delivery schedule

| Deadline | Suggested lead | Evidence due |
|---|---|---|
| Week 1 | Research lead | Baseline register, data permissions, frozen partitions and metric definitions |
| Week 3 | Vision lead | Three-seed severity comparison, initial detector results and clean-car manifest |
| Week 4 | Data lead and supervisor | Written Route A or B decision based on eligible cases and expected precision |
| Week 6 | Vision lead | Detector comparison, independent negatives and example failures |
| Week 7 | Component lead | Panel comparison, annotation agreement and multi-view feasibility |
| Week 9 | Evaluation lead | Verifier decision, transfer results and clean-car error analysis |
| Week 10 | Pricing lead | Invoice comparison and CQR report, or a clearly scoped pilot |
| Week 11 | All authors | Frozen results, manuscript draft and demo rehearsal |
| Week 12 | Independent teammate | Reproduction check, final PDF and presentation package |

### Demonstration and release checklist

- [ ] Show a clean car, a subtle scratch, a multi-panel dent and a poor-quality image. Display predicted masks, visible severity and uncertainty or an explicit request for another view.
- [ ] In Route A, show catalog lines, learned correction and estimated range for a supported vehicle. In Route B, label any price as an unvalidated catalog illustration. Do not display a fabricated confidence interval.
- [ ] Explain one failure and the experiment that revealed it. A missed detection cannot establish that the vehicle has no damage.
- [ ] Deliver a README with setup instructions, a run register, reproducible tables, a short demo and the final manuscript. Exclude private invoices and restricted images.
- [ ] Keep consumer photo capture, insurance integrations and automated settlement decisions outside the conference claims. Future deployment requires separate prospective testing and human review.

**Final submission decision** · Submit when the selected question has a fair baseline, independent evaluation, traceable results and an honest account of limitations. Report negative outcomes. If the evidence remains insufficient for either route, present the work as a capstone pilot and document the missing validation.
