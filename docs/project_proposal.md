# Project Proposal
**AI-Based Alzheimer's Disease Classification Using Brain MRI Images: A Leakage-Aware, Explainable Comparison of Handcrafted and Deep Features**
DSAI 413 Multimedia Analytics, Fall 2026, Zewail City. Team: *[names / IDs, max. 4]*

## 1. Problem statement
Public 2D brain-MRI datasets for Alzheimer's disease are popular benchmarks, and many papers and notebooks
report >95% accuracy on them. These datasets contain many axial slices per subject but no subject
identifiers, and they are usually split at image level. Slices of the same brain then appear in both the
training and the test set, so the reported accuracy may measure memorisation of individual brains rather
than recognition of disease-related patterns in new people. This project builds a reproducible, explainable
classification pipeline and measures how much this effect changes the conclusions.

**Research question.** How well do a handcrafted-texture model (LBP/GLCM + SVM) and a transfer-learned CNN
(ResNet-18) classify dementia stage on *unseen subjects*, how does that compare with a naive image-level
evaluation, and what do explanation maps show about what the models use?

## 2. Objectives
1. Select and document a public dataset: source, licence, labels, format, class distribution.
2. Audit it for duplicates, artifacts and hidden subject structure; build leakage-aware 70/15/15 splits.
3. Extract handcrafted (intensity, LBP, GLCM) and deep (ResNet-18) features.
4. Train and compare at least 2 models (including at least 1 deep model) on identical partitions.
5. Evaluate with overall and class-wise metrics, specificity, one-vs-rest ROC-AUC and PR-AUC, and confidence intervals.
6. Apply Grad-CAM and occlusion sensitivity, including sanity checks, to correct and incorrect predictions.
7. Report limitations honestly, without clinical claims.

## 3. Dataset
"Alzheimer MRI 4-class" dataset (6,400 axial T1 slices, 128×128 JPEG; Mild / Moderate / Non / Very Mild
Demented), the widely used Kaggle collection, obtained from the Hugging Face mirror `Falah/Alzheimer_MRI`
(Apache-2.0, pinned revision). Its original source is described informally as derived from OASIS, but this
cannot be confirmed. No subject IDs are provided. Folder labels are treated as *dataset-defined categories*,
not confirmed diagnoses.

**Primary task:** 3-class classification (Non-Demented / Very Mild / Mild-or-Moderate). Our audit found that
the 6,400 images form 200 groups of 32 slices, i.e. 200 subjects, and that Moderate contains only 2 subjects.
That is too few to train, tune and test at subject level, so Moderate is merged with Mild. The merge is
reported as a class regrouping.
**Secondary analysis:** the same pipeline under a naive image-level split, to quantify leakage.

## 4. Methodology
| Stage | Method |
|---|---|
| Audit | class counts, sizes/formats, MD5 exact duplicates, pixel-correlation near-duplicate graph → inferred subjects |
| Split | 70/15/15 at subject level, stratified, seed 42; test set untouched until final evaluation |
| Preprocessing | per-image min-max normalisation; 224×224 + ImageNet normalisation for CNN; no denoising (data already skull-stripped/registered) |
| Augmentation | training only: rotation ±10°, translation 5%, scale ±5%, brightness/contrast ±10% |
| Features | 32-bin intensity histogram + moments; uniform LBP (P=8,R=1) whole-image + 4×4 grid; GLCM Haralick features (3 distances × 4 angles) |
| Models | LBP/GLCM + SVM (RBF), LBP/GLCM + Random Forest, frozen ResNet-18 + logistic regression, fine-tuned ResNet-18 |
| Tuning | grouped 5-fold CV on train (classical); validation macro-F1 early stopping (CNN) |
| Evaluation | accuracy, balanced accuracy, per-class P/R/specificity/F1, macro averages, OvR ROC-AUC, PR-AUC, confusion matrix, subject-bootstrap 95% CI, subject-level accuracy, time/size |
| XAI | Grad-CAM (layer4), occlusion sensitivity, outside-brain attention share, model-randomisation sanity check |

## 5. Timeline (6 weeks)
| Week | Work | Deliverable |
|---|---|---|
| 1 | Literature search, dataset selection, proposal | Proposal |
| 2 | Download, audit, splits, EDA | Literature review, audit figures |
| 3 | Handcrafted features + classical models | Baseline results |
| 4 | ResNet-18 transfer learning, tuning on validation | Deep model results |
| 5 | Final test evaluation, explainability, error analysis | Results tables & figures |
| 6 | Report, slides, demo, packaging | Final report, presentation, archive |

## 6. Expected outcomes and risks
A reproducible pipeline, a fair four-model comparison, and a quantified leakage effect. **Risks:** a small
number of subjects (wide confidence intervals), unknown provenance of the labels, a CPU-only budget (limits
3D models and ViTs). The project is an educational research prototype and **not a diagnostic tool.**
