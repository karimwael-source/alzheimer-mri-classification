# Requirements Checklist: DSAI 413 Final Project (Alzheimer's MRI Classification)

Every requirement in the project description, with where it is satisfied.
`[x]` = done · `[ ]` = **your team must do it** (cannot be done by code).

## A. Task choice (§1)
- [x] At least one primary task chosen → **3-class** (Non / Very Mild / Mild-or-Moderate), justified: Moderate = 2 subjects only (report §3.1)
- [x] Class regrouping justified and reported (report §3.1, `make_splits.py`)
- [x] Optional extension → controlled **leakage experiment** (subject vs image split), report §5.2

## B. Dataset (§4 + mandatory integrity rules)
- [x] Public dataset selected; source, licence, labels, format, class distribution documented (report §3, `data/raw/provenance.json`)
- [x] Labels treated as dataset-defined categories, not confirmed diagnoses (report §3)
- [x] Class counts inspected (`results/tables/class_distribution.csv`, `class_distribution.png`)
- [x] Image dimensions and file formats inspected (`audit_summary.csv`)
- [x] Duplicates inspected: exact (MD5) + near-duplicates (correlation graph) (`audit_data.py`)
- [x] Visible artifacts inspected: borders, empty images (`audit_summary.csv`)
- [x] Split **before** augmentation; augmentation on training data only (`cnn_common.TRAIN_TF`)
- [x] Patient-level split: no IDs exist, so subjects were **inferred** (200 × 32 slices) and split by subject; the remaining uncertainty is stated (report §7)
- [x] Test set untouched during model selection/tuning (grouped CV on train, validation early stopping)
- [x] Filtering/exclusions/regrouping reported (none excluded; Moderate merged)

## C. Task 1: Literature review
- [x] ≥ 8–10 papers → 20 (`docs/literature_review.md`/`.docx`)
- [x] ≥ 5 from the last five years → 6 (2021–2023)
- [x] Covers MRI-AD classification, CNN/transfer learning, ViT/attention, XAI, leakage/generalisation
- [x] Clear research gap / motivation (§7 of the review)
- [ ] **Verify every citation in Google Scholar and add DOIs / your required citation style**

## D. Task 2: Data collection & preprocessing
- [x] Downloaded and organised; source, access date and licence recorded (`download_data.py`, `provenance.json`)
- [x] Class distribution + representative images visualised (`sample_grid.png`, `mean_image_per_class.png`)
- [x] Consistent resizing (native 128² for features, 224² for CNN, justified)
- [x] Documented intensity normalisation (per-image min-max + ImageNet constants)
- [x] Denoising/contrast enhancement deliberately not applied, justified (report §4.1)
- [x] Conservative, anatomically reasonable training-only augmentation
- [x] 70/15/15 train/val/test split (`data/splits.csv`, `split_summary.csv`)
- [x] Leakage avoided: duplicates/subjects, scaling fitted on train only, no test tuning

## E. Task 3: Feature extraction
- [x] Handcrafted: intensity histogram + LBP (4×4 grid) + GLCM (`features.py`)
- [x] Deep: ResNet-18 embeddings (frozen) and fine-tuned CNN features
- [x] Features explained (report §4.2); scaling fitted on training data only (inside `Pipeline`)

## F. Task 4: Model development
- [x] ≥ 2 models including ≥ 1 deep model → 4 models (SVM, RF, ResNet-18 frozen+LR, ResNet-18 fine-tuned)
- [x] Suggested baseline LBP/GLCM + SVM vs ResNet-18 transfer learning, both included
- [x] Same partitions and comparable conditions for all models
- [ ] *(optional)* ViT / Swin / ensemble: not done (CPU budget), listed as future work

## G. Task 5: Evaluation
- [x] Accuracy, precision, recall/sensitivity, F1, confusion matrix (`test_metrics_*.csv`, `cm_*.png`)
- [x] Per-class + macro-averaged P/R/F1
- [x] ROC-AUC with a stated multiclass strategy (one-vs-rest, macro) + PR-AUC (`roc_*.png`)
- [x] Specificity reported, with its calculation explained (one-vs-rest, report §4.4)
- [x] Cross-validation where feasible (grouped 5-fold for classical tuning); split strategy reported
- [x] Training time, inference time, model size (`efficiency.csv`, report §5.3)
- [x] Extra: subject-bootstrap 95% CIs, subject-level accuracy, majority-class baseline

## H. Task 6: Explainability
- [x] ≥ 1 method → Grad-CAM **and** occlusion sensitivity (`explain.py`)
- [x] Correct and incorrect predictions for every class (`xai_examples__*.png`)
- [x] Checked for artifacts (outside-brain attention share) + sanity check (`xai_summary__*.csv`)
- [x] States clearly what explanations can and cannot establish (report §6)

## I. Task 7: Documentation & reproducibility
- [x] Organised project folder + README
- [x] `requirements.txt` (pinned versions)
- [x] Documented scripts for preprocessing, training, evaluation, explainability (`src/`, docstrings)
- [x] Data split, seed, configuration, hyperparameters, software versions recorded (`config.py`, `splits.csv`, `*__runinfo.json`)
- [x] Trained models saved (`models/`) + retraining instructions (`run_all.sh`)
- [x] Result figures, tables, confusion matrices, explanation examples (`results/`)
- [x] Pushed to a private GitHub repository (see README for the URL)

## J. Deliverables (§7)
- [x] Project proposal (10%): `docs/project_proposal.md/.docx`
- [x] Literature review (10%): `docs/literature_review.md/.docx`
- [x] Working code (25%): `src/`, `run_all.sh`
- [x] Experimental results (20%): `results/`
- [x] Final report (25%), with all 10 required sections: `report/final_report.md/.docx`
- [x] Presentation slides: `docs/presentation.pptx`
- [ ] **Oral presentation + live/recorded demo**: rehearse; demo with `python src/demo_predict.py`
- [ ] **Fill in team names/IDs** (max. 4) in the proposal, report and slides
- [ ] **Compress with WinRAR (.rar)** and upload to Moodle (a `.zip` is provided; re-pack as `.rar` if required). No restricted or identifiable data is included.

## K. Report structure (§8)
- [x] Title page & abstract · [x] Introduction & problem · [x] Literature review · [x] Dataset & governance
- [x] Methodology · [x] Results · [x] Discussion & explainability · [x] Limitations & ethics
- [x] Conclusion & future work · [x] References & appendix

## L. Ethics (§11)
- [x] Licence respected, dataset and resources cited; no re-identification attempted
- [x] Class imbalance, provenance, demographic limits and generalisability discussed
- [x] Leakage prevented in splitting, augmentation, scaling and tuning
- [x] No clinical-readiness claims; "educational research prototype" stated in README, report, slides, demo

## M. Deadline & team
- [ ] **Deadline in the brief: 2/12/2026.** If that means 2 December 2026, it was **yesterday** (today is 3 Dec 2026). Check with the instructor or Moodle immediately.
- [ ] Team ≤ 4 members
