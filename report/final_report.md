# AI-Based Alzheimer's Disease Classification Using Brain MRI Images
## A Leakage-Aware, Explainable Comparison of Handcrafted and Deep Features

**DSAI 413 Multimedia Analytics, Final Project, Fall 2026**
School of Computational Sciences and Artificial Intelligence, Zewail City of Science, Technology and Innovation
Team: *[Name 1 (ID)], [Name 2 (ID)], [Name 3 (ID)], [Name 4 (ID)]*. Instructor: Dr. Saeed Mohsen

> **Disclaimer.** This work is an educational research prototype. It is not a clinical diagnostic tool and must
> not be used for medical decisions.

---

## Abstract
We built a reproducible pipeline for classifying dementia stage from 2D brain-MRI slices, using the public
4-class "Alzheimer MRI" dataset (6,400 axial slices, 128×128). The dataset ships without subject identifiers.
Our audit showed that its images form **200 groups of exactly 32 near-identical, label-consistent slices**,
which we interpret as 200 subjects. The *Moderate Demented* class contains only two of them. We therefore
defined a 3-class task (Non-Demented / Very Mild / Mild-or-Moderate) and partitioned the data
**by subject** (70/15/15). We compared four models on identical partitions: LBP+GLCM texture features with an
SVM or a Random Forest, frozen ImageNet ResNet-18 embeddings with logistic regression, and a fine-tuned
ResNet-18. On unseen subjects the fine-tuned ResNet-18 performed best (accuracy 0.52, macro-F1 0.45
[95% CI 0.31–0.60], 20/31 subjects correct after slice aggregation). Every model scored far lower than when the
same code was evaluated with a naive image-level split (macro-F1 up to 0.977 for ResNet-18 and 0.81
for the SVM). Grad-CAM concentrated on central brain structures and passed a weight-randomisation sanity check,
but the maps barely differed between classes. We conclude that the near-perfect accuracies often reported on
this dataset mostly reflect slice-level leakage, and that generalising to new subjects from single 2D slices
remains hard.

## 1. Introduction and problem statement
Alzheimer's disease (AD) is the most common cause of dementia. Structural MRI shows atrophy that comes with it:
enlarged ventricles, widened sulci, and shrinkage of the medial temporal lobe. Machine learning on MRI is
widely studied as a decision-support tool. Easy-to-download 2D slice datasets have made AD classification a
popular benchmark, and accuracies above 95% are often reported for them. These datasets have a structural
problem, though: each subject contributes many slices, and no subject IDs are provided. A random split by image
can put adjacent slices of the same brain into both training and test sets. The model can then score well by
recognising the *individual* rather than the *disease* [7, 16].

**Research question.** On such a dataset, how well do handcrafted-texture and transfer-learned CNN models
generalise to subjects they have never seen? How much does a naive split inflate the result, and what do
explanation maps reveal about the evidence the models use?

**Contributions.** (1) A dataset audit that recovers the hidden subject structure from the pixels alone.
(2) A leakage-aware, fully reproducible pipeline. (3) A fair comparison of four models under identical
partitions, with class-wise metrics and subject-level confidence intervals. (4) A controlled experiment that
quantifies leakage. (5) A critical explainability analysis with an artifact check and a sanity check.

## 2. Literature review
The full review (20 references, 6 from 2021 or later) is in `docs/literature_review.md`. In summary:
cohort studies (ADNI [1], OASIS [2]) enabled data-driven AD classification. Deep CNNs, usually ImageNet ResNets
[5] or EfficientNets [6], became the standard approach [3, 4]. Vision Transformers [8, 9] are competitive but
need a lot of data [10]. Grad-CAM, LIME and SHAP [11–13] are widely used to explain such models, but their
outputs can mislead [14, 15]. Most importantly, Wen et al. [7] and Yagis et al. [16] showed that splitting
slices instead of subjects inflates AD-classification accuracy, sometimes from near chance to above 90%.
DeGrave et al. [17] showed that models can exploit dataset shortcuts. **Gap:** the popular 4-class Kaggle
dataset is still benchmarked with image-level splits, because no subject IDs exist for it. We show that the
subject structure can be recovered, and we measure the effect of using it.

## 3. Dataset description and data governance
| Item | Value |
|---|---|
| Source | Hugging Face `Falah/Alzheimer_MRI`, revision `daac24f9…` (mirror of the Kaggle 4-class Alzheimer MRI dataset) |
| Licence / terms | Apache-2.0 as declared on the dataset card; cited below |
| Access date | 2026-12-03 |
| Content | 6,400 axial T1-weighted slices, JPEG, 8-bit greyscale, 128×128, skull-stripped and spatially normalised |
| Labels (dataset-defined) | Mild Demented 896 · Moderate Demented 64 · Non-Demented 3,200 · Very Mild Demented 2,240 |
| Original provenance | not formally documented; often described as derived from OASIS. Labels are treated as *dataset categories*, not verified diagnoses |
| Identifiers / demographics | none provided |

![Class distribution](../results/figures/class_distribution.png)

![Representative images](../results/figures/sample_grid.png)

### 3.1 Integrity audit (`src/audit_data.py`)
* **Formats and sizes:** all 6,400 files are 128×128 8-bit greyscale JPEGs, so no resizing was needed for
  consistency.
* **Exact duplicates:** none (MD5 of the pixel data).
* **Visible artifacts:** no non-black borders, no embedded text, no empty images. The brain occupies about 50%
  of every image (49–52%).
* **Near-duplicates and hidden subjects:** we computed the Pearson correlation between every pair of images
  (downsampled to 64×64). **Every** image has a neighbour with correlation ≥ 0.987 (median 0.993), and that
  neighbour **always has the same label**. Linking all pairs with correlation ≥ 0.98 gives **exactly 200
  connected groups, each of exactly 32 images**, all label-pure. Each group shows one brain at successive
  axial levels (figure below). We therefore treat each group as one subject. Because this is inferred, we
  call them "inferred subjects".
* **Leakage in the provider's split:** for 2,049 images, the nearest neighbour lies on the other side of the
  dataset's own train/test split. We did not reuse that split.
* **Class regrouping (reported):** inferred subjects per class are Mild 28, **Moderate 2**, Non-Demented 100,
  Very Mild 70. Two subjects cannot provide training, validation *and* test data, so Moderate was merged with
  Mild into **Mild_or_Moderate_Demented**. The final task is 3-class. No images were excluded.

![Nearest-neighbour similarity](../results/figures/nearest_neighbour_similarity.png)

![Slices from four inferred subjects](../results/figures/near_duplicates_examples.png)

### 3.2 Partitions (`src/make_splits.py`, `data/splits.csv`)
We made the split before any preprocessing, feature scaling or augmentation. **Primary (subject-level):**
inferred subjects were split 70/15/15 within each original class (seed 42). The two Moderate subjects went to
train and test respectively. No subject appears in more than one partition (this is asserted in the code).
**Leakage demo (image-level):** a stratified random 70/15/15 split of images. All 200 subjects then appear in
both train and test. The test partition was used once, for the final evaluation only.

| Scheme | Partition | Images | Subjects | Mild | Moderate | Non | Very Mild |
|---|---|---|---|---|---|---|---|
| subject | train | 4480 | 140 | 640 | 32 | 2240 | 1568 |
| subject | val | 928 | 29 | 128 | 0 | 480 | 320 |
| subject | test | 992 | 31 | 128 | 32 | 480 | 352 |
| image (leaky) | train | 4480 | 200 | 627 | 45 | 2240 | 1568 |
| image (leaky) | val | 960 | 198 | 134 | 10 | 480 | 336 |
| image (leaky) | test | 960 | 200 | 135 | 9 | 480 | 336 |

### 3.3 Governance and ethics
We used only public, de-identified data under the declared licence, and made no attempt to identify anyone.
The archive does not include the image data, which `download_data.py` re-downloads from the pinned revision.

## 4. Methodology
### 4.1 Preprocessing
* **Intensity normalisation:** per-image min-max scaling to [0, 255]. This is computed from the image itself,
  so nothing is fitted across the dataset. For the CNN we additionally apply fixed ImageNet mean/std
  normalisation, after replicating the grey channel ×3.
* **Resizing:** handcrafted features use the native 128×128. The CNN resizes to 224×224, the resolution it
  was pre-trained at, which also gives a 7×7 Grad-CAM map instead of 4×4.
* **No denoising or contrast enhancement:** the images are already skull-stripped and normalised, and
  smoothing could erase the fine cortical and sulcal texture that carries the atrophy signal.
* **Augmentation (training only, CNN):** rotation ±10°, translation ±5%, scale ±5%, brightness/contrast ±10%.
  No flips (hemispheric asymmetry may be informative), no elastic warps, no crops that remove tissue.

### 4.2 Feature extraction (`src/features.py`)
* **Handcrafted (283-D):**
  * 32-bin intensity histogram of brain pixels, plus mean, std, skewness, kurtosis and 5 percentiles. These
    capture tissue contrast and the proportion of CSF.
  * Uniform LBP (P=8, R=1), as a whole-image histogram and per cell of a 4×4 grid. These capture local texture
    such as sulcal widening, and the grid keeps coarse location (ventricles vs cortex).
  * GLCM Haralick features (contrast, dissimilarity, homogeneity, energy, correlation, ASM) at distances
    1/2/4 and angles 0/45/90/135°, on 32 grey levels.
* **Deep:** 512-D global-average-pooled activations of an ImageNet ResNet-18, either frozen or fine-tuned.
* **Leakage control:** standardisation lives inside a scikit-learn `Pipeline`, so it is re-fitted on the
  training fold only. No feature selection was used.

### 4.3 Models and training
| Model | Details | Hyperparameter selection |
|---|---|---|
| LBP+GLCM + SVM | RBF kernel, `class_weight=balanced` | C ∈ {1,10,100}, γ ∈ {scale,1e-3,1e-4}; 5-fold **StratifiedGroupKFold by subject** on train, macro-F1 |
| LBP+GLCM + Random Forest | 400 trees, balanced | max_depth ∈ {None,20}, min_samples_leaf ∈ {1,5}; same CV |
| ResNet-18 frozen + LogReg | ImageNet weights, no fine-tuning; multinomial LR, balanced | C ∈ {1e-3…1}; same CV |
| ResNet-18 fine-tuned | ImageNet init, new 3-way head; AdamW (backbone 1e-4, head 1e-3, wd 1e-4), cosine LR, batch 32, ≤10 epochs; class-weighted cross-entropy | early stopping (patience 3) on **validation** macro-F1 |

Under the image-level scheme, the same code used plain StratifiedKFold, reproducing the naive practice. All
models saw exactly the same partitions. Seeds, software versions, chosen hyperparameters, timings and model
sizes are saved in `results/predictions/*__runinfo.json`. We ran on a 4-core CPU without a GPU.

### 4.4 Evaluation
On the test partition we report accuracy, balanced accuracy, per-class precision, recall (sensitivity),
specificity and F1, and their macro averages. **Specificity** for class *k* is computed one-vs-rest from the
confusion matrix: TN_k / (TN_k + FP_k). **ROC-AUC** is one-vs-rest, macro-averaged over the three classes, and
**PR-AUC** is one-vs-rest average precision, macro-averaged. Slices of one subject are not independent, so
95% confidence intervals come from a **subject-level (cluster) bootstrap** with 2,000 resamples of test
subjects. We also report **subject-level accuracy**, obtained by averaging slice probabilities per subject.
For reference, a majority-class predictor achieves accuracy 0.48 and macro-F1 0.22 on the subject-level
test set, and a uniform random predictor has macro-F1 ≈ 0.33.

### 4.5 Explainability (`src/explain.py`)
Grad-CAM [11] on `layer4` and occlusion sensitivity (16×16 zero patch, stride 8) for one correct and one
incorrect test example per class. We added two quantitative checks: (a) the **share of Grad-CAM mass outside
the brain mask**, to detect background or border shortcuts, on 180 test images; (b) a **model-randomisation
sanity check** [14], the Spearman correlation between Grad-CAM maps of the trained model and of the same
network with randomised `layer4` and `fc` weights.

## 5. Experimental results
### 5.1 Main result: unseen subjects (subject-level split, 31 test subjects / 992 slices)
| Model | Acc. | Bal. acc. | Macro-P | Macro-R | **Macro-F1 [95% CI]** | ROC-AUC (OvR) | PR-AUC | Subject acc. (n=31) |
|---|---|---|---|---|---|---|---|---|
| LBP+GLCM + SVM | 0.408 | 0.366 | 0.368 | 0.366 | 0.366 [0.25–0.47] | 0.612 | 0.429 | 0.419 |
| LBP+GLCM + RF | 0.402 | 0.384 | 0.360 | 0.384 | 0.367 [0.24–0.49] | 0.613 | 0.420 | 0.419 |
| ResNet-18 frozen + LR | 0.456 | 0.433 | 0.420 | 0.433 | 0.424 [0.31–0.52] | 0.626 | 0.436 | 0.419 |
| **ResNet-18 fine-tuned** | **0.523** | **0.460** | **0.481** | **0.460** | **0.454 [0.31–0.60]** | **0.633** | **0.472** | **0.645** |

**Per-class results of the best model (ResNet-18 fine-tuned, test):**

| Class | Precision | Recall / sensitivity | Specificity | F1 | Support (slices) |
|---|---|---|---|---|---|
| Non-Demented | 0.676 | 0.529 | 0.762 | 0.594 | 480 |
| Very Mild | 0.450 | 0.671 | 0.548 | 0.538 | 352 |
| Mild/Moderate | 0.319 | 0.181 | 0.926 | 0.231 | 160 |

![Confusion matrix, ResNet-18, subject split](../results/figures/cm_resnet18_finetune__split_subject.png)

![ROC curves, ResNet-18, subject split](../results/figures/roc_resnet18_finetune__split_subject.png)

Observations:
* The fine-tuned CNN is best on every metric, but its confidence intervals **overlap** with those of all other
  models. With 31 test subjects, we cannot claim a statistically reliable ranking.
* Its slice accuracy (0.52) is only slightly above the majority-class rate (0.48). Averaging over each
  subject's 32 slices helps: 20 of 31 subjects (0.65) are correct.
* The Mild/Moderate class is the weakest: recall 0.18, with most of its slices predicted as Very Mild. The one
  test subject from the original *Moderate* class was classified as Very Mild. Errors therefore fall mostly
  between **adjacent** severity levels, which fits the continuous nature of disease progression and the
  coarse labels.
* The handcrafted models are close to chance on new subjects.

### 5.2 Leakage experiment: identical code, image-level split
| Model | Macro-F1, subject split | Macro-F1, image split (leaky) | Accuracy, subject → image |
|---|---|---|---|
| LBP+GLCM + SVM | 0.366 | 0.812 | 0.408 → 0.832 |
| LBP+GLCM + RF | 0.367 | 0.744 | 0.402 → 0.760 |
| ResNet-18 frozen + LR | 0.424 | 0.643 | 0.456 → 0.670 |
| ResNet-18 fine-tuned | 0.454 | 0.977 | 0.523 → 0.973 |

![Leakage comparison](../results/figures/leakage_comparison.png)

When test slices come from brains seen in training, every model looks strong. ROC-AUC rises to 0.95 for the
SVM and 0.999 for ResNet-18. The training curves show the same effect: under the subject split,
ResNet-18's training loss fell from 0.80 to 0.07 while validation macro-F1 stayed between 0.45 and 0.54, a
sign of memorising individuals. Under the image split, validation macro-F1 rose steadily to
0.98, because the "validation" brains were the training brains.

![Confusion matrix, ResNet-18, image split](../results/figures/cm_resnet18_finetune__split_image.png)

### 5.3 Efficiency
| Model | Training time | Inference / image | Size |
|---|---|---|---|
| LBP+GLCM + SVM | 145 s (incl. grid search) + 45 s features | 0.8 ms (+ ~7 ms features) | 8.1 MB |
| LBP+GLCM + RF | 45 s | 0.2 ms | 21.6 MB |
| ResNet-18 frozen + LR | 7 s (+ ~2 min embedding) | ≈ ResNet-18 forward | 44.7 MB |
| ResNet-18 fine-tuned | 24 min (6 epochs, CPU) | 17.5 ms (CPU) | 44.8 MB |

## 6. Discussion and explainability analysis
![Grad-CAM and occlusion: correct and incorrect predictions](../results/figures/xai_examples__split_subject.png)

![Class-average Grad-CAM](../results/figures/xai_class_mean__split_subject.png)

* **Where the model looks.** Grad-CAM mostly highlights the centre of the brain: lateral ventricles, the
  periventricular area and deep grey matter. These are plausible places to look for atrophy, since
  ventricular enlargement is a classic AD marker. In the correct Very Mild example the map centres on the enlarged
  ventricles.
* **Artifact check.** About 26% of Grad-CAM mass lies outside the brain mask, while background makes up about
  50% of the image (0.256 for wrong and 0.260 for correct predictions). Attention is therefore concentrated on
  brain tissue, at roughly twice its area share. The remaining outside mass mostly comes from upsampling a 7×7
  map. We found no border, text or corner shortcut, consistent with the clean audit.
* **Sanity check.** Maps from the trained network and the randomised network correlate weakly (mean Spearman
  ρ = 0.14). The maps therefore depend on the learned weights and are not simply an edge detector, so they
  pass the test of [14].
* **What the maps cannot establish.** (1) The class-average maps are almost identical for all three classes.
  The network seems to attend to the same central region and change its *reading* of it, so the maps do not
  localise class-specific evidence. (2) Occlusion and Grad-CAM often disagree. In the correct Very Mild example, Grad-CAM
  highlights the ventricles while occlusion marks a small patch of right fronto-lateral cortex.
  Explanations depend on the method. (3) A plausible region does not mean a correct reason: the model may
  respond to slice level or global brain size within that region. Explanation maps are tools for inspecting
  the model, **not evidence of clinical reasoning**.
* **Explanations did not reveal the leakage.** We ran the same analysis on the leaky image-split ResNet-18
  (test macro-F1 0.977). Its maps look equally plausible: 26% of mass outside the brain, Spearman ρ ≈ 0.14
  against the randomised network (`results/tables/xai_summary__split_image.csv`, Appendix E). A model that
  largely recognises *individual brains* cannot be told apart from one that tries to read pathology by looking
  at its saliency maps. Only the leakage-aware evaluation exposed the difference, which illustrates the limits
  of post-hoc explanation pointed out by [14, 15].
* **Why performance on new subjects is low.** There are only 140 training subjects (about 20 in the
  Mild/Moderate class). Single 2D slices at 128×128 carry limited information, and adjacent CDR stages are
  subtle and overlap biologically. The 32 slices of a subject are highly correlated, so the effective sample
  size is close to 140, not 4,480. This explains why the networks overfit within 1–3 epochs.

## 7. Limitations and ethical considerations
* **Inferred subjects.** We found 200 groups × 32 slices with 0 mixed-label groups. This is very strong
  evidence of subject structure, but it is not verified against real IDs. Two groups could belong to one
  person (e.g. repeat scans), which would make our estimates *still* slightly optimistic.
* **Small test set.** 31 subjects give wide confidence intervals; only one subject from the original Moderate
  class is in test. We could not afford repeated subject-level cross-validation of the CNN on CPU, though the
  classical models used grouped 5-fold CV for tuning.
* **Labels and provenance.** The source, scanner protocols, diagnosis criteria, and age/sex/ethnicity
  distribution are undocumented. Results may not transfer to other populations or scanners, and there is no
  external validation.
* **Class regrouping** to 3 classes changes the task compared with the 4-class results reported elsewhere.
* **Method scope.** 2D slices only (no 3D context). No Vision Transformer or 3D CNN because of the CPU budget.
* **Ethics.** We used only public de-identified data under its licence, cited the dataset and all methods, and
  make no clinical claims. A tool like this would need prospective, external, multi-site validation, expert
  review and regulatory approval before any clinical use.

## 8. Conclusion and future work
We delivered a reproducible, leakage-aware and explainable pipeline for Alzheimer's-related MRI
classification. The dataset audit turned out to be the decisive step. It showed that the popular 4-class
dataset contains 200 subjects × 32 slices with only two Moderate subjects, and that image-level splitting turns
a model that is barely better than chance on new people (macro-F1 0.37–0.45) into one that looks excellent
(up to 0.977). The fine-tuned ResNet-18 was the best model on unseen subjects, but not significantly
so. **Future work:** cohorts with real subject IDs and clinical variables (OASIS-1/-3, ADNI) under their data
use agreements; 3D or multi-slice subject-level models; repeated grouped cross-validation; ViT/Swin backbones
with self-supervised pre-training; external-site validation; and quantitative comparison of explanation maps
with atlas regions such as the hippocampus and ventricles.

## References
Numbered as in `docs/literature_review.md`:
[1] Jack et al., 2008 (ADNI) · [2] Marcus et al., 2007 (OASIS) · [3] Ebrahimighahnavieh et al., 2020 ·
[4] Basaia et al., 2019 · [5] He et al., 2016 · [6] Tan & Le, 2019 · [7] Wen et al., 2020 ·
[8] Dosovitskiy et al., 2021 · [9] Liu et al., 2021 · [10] Shamshad et al., 2023 · [11] Selvaraju et al., 2017 ·
[12] Ribeiro et al., 2016 · [13] Lundberg & Lee, 2017 · [14] Adebayo et al., 2018 · [15] Rudin, 2019 ·
[16] Yagis et al., 2021 · [17] DeGrave et al., 2021 · [18] Varoquaux & Cheplygina, 2022 · [19] Ojala et al., 2002 ·
[20] Haralick et al., 1973.
**Dataset:** "Alzheimer MRI Disease Classification Dataset", Hugging Face `Falah/Alzheimer_MRI` (Apache-2.0),
accessed 2026-12-03, mirror of the Kaggle 4-class Alzheimer MRI dataset.
**Software:** PyTorch/torchvision, scikit-learn, scikit-image, NumPy, pandas, Matplotlib, seaborn.

## Appendix
* A. Full metric tables: `results/tables/test_metrics_overall.csv`, `test_metrics_per_class.csv`
* B. All confusion matrices and ROC curves: `results/figures/cm_*.png`, `roc_*.png`
* C. Run configurations, hyperparameters, versions, training curves: `results/predictions/*__runinfo.json`
* D. Exact data partition: `data/splits.csv`
* E. Explainability for the leaky model: `results/figures/xai_examples__split_image.png`
* F. Reproduction: `README.md`, `run_all.sh`
