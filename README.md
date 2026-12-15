# Alzheimer's Disease Classification from Brain MRI — a leakage-aware, explainable comparison

DSAI 413 Multimedia Analytics, Final Project (Fall 2026), Zewail City.
**Educational research prototype only — not a medical device and not a substitute for diagnosis.**

## What this project does
* Uses the public 4-class "Alzheimer MRI" dataset (6,400 axial slices, 128×128).
* **Audits** the dataset and finds that it consists of **200 subjects × 32 slices**, recovered from image similarity because no subject IDs are provided. Moderate Demented contains only **2 subjects**.
* Builds a **subject-level** 70/15/15 split (primary) and a naive **image-level** split (to measure leakage).
* Compares 4 models on identical partitions:
  LBP+GLCM+SVM · LBP+GLCM+Random Forest · frozen ResNet-18 + Logistic Regression · fine-tuned ResNet-18.
* Reports overall, class-wise and subject-level metrics with bootstrap 95% CIs.
* Explains the CNN with Grad-CAM and occlusion sensitivity, an outside-brain (artifact) check and a weight-randomisation sanity check.

Results and their discussion are in [`report/final_report.md`](report/final_report.md) (also `.docx`).

## Repository layout
```
src/
  config.py            all paths, seed (42), classes, hyperparameters
  download_data.py     1. download pinned dataset revision -> data/images/<class>/*.png
  audit_data.py        2. counts, formats, duplicates, subject grouping, EDA figures
  make_splits.py       3. data/splits.csv (split_subject = primary, split_image = leakage demo)
  features.py          4. handcrafted features (intensity hist + LBP grid + GLCM)
  train_classical.py   5a. SVM, Random Forest   (--scheme)
  train_deepfeat.py    5b. frozen ResNet-18 embeddings + Logistic Regression
  train_cnn.py         5c. ResNet-18 fine-tuning (--scheme)
  evaluate.py          6. all metrics/tables/figures on the held-out test set
  explain.py           7. Grad-CAM, occlusion, artifact & sanity checks (--scheme)
  common.py, cnn_common.py, md_to_docx.py   helpers
data/splits.csv        exact partition of every image (rebuilt by make_splits.py; not committed)
results/tables         CSV tables (audit, splits, metrics, per-class, efficiency, XAI)
results/figures        all figures
results/predictions    per-image probabilities + run info (hyperparameters, versions, timings)
models/                trained models (.pkl / .pt) — not committed, rebuilt by run_all.sh
docs/                  proposal, literature review, presentation
report/                final report (.md + .docx)
REQUIREMENTS_CHECKLIST.md   brief requirements -> where each is satisfied
```

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
./run_all.sh          # ~2 h on a 4-core CPU; a GPU makes train_cnn.py much faster
```
The dataset is downloaded automatically from Hugging Face (`Falah/Alzheimer_MRI`, revision
`daac24f9`). Data are **not** included in this repository; run `src/download_data.py`.
All randomness is seeded (`SEED = 42`); software versions are written to
`results/predictions/*__runinfo.json`. Minor numeric differences across hardware/library builds are possible
for the CNN.

The trained weights are **not** committed either (see below): the last three steps of `run_all.sh`
(`train_classical.py`, `train_deepfeat.py`, `train_cnn.py`) write `models/`, and every figure, table and
prediction file under `results/` can be rebuilt from there.

## Preprocessing and features
* **Intensity normalisation:** per-image min-max to [0, 255], computed from the image itself, so nothing is
  fitted across the dataset; the CNN additionally gets fixed ImageNet mean/std after the grey channel is
  replicated x3.
* **Resizing:** 128x128 (native) for the handcrafted features, 224x224 for the CNN.
* **No denoising or contrast enhancement:** the slices are already skull-stripped and normalised, and
  smoothing would erase the fine cortical and sulcal texture that carries the atrophy signal.
* **Augmentation, training set only (CNN):** rotation +-10 deg, translation +-5%, scale +-5%,
  brightness/contrast +-10%. No flips, no elastic warps, no crops that remove tissue.
* **Handcrafted features (283-D):** 32-bin intensity histogram plus mean/std/skew/kurtosis/percentiles, uniform
  LBP (P=8, R=1) as a whole-image histogram and over a 4x4 grid, and GLCM Haralick features at distances
  1/2/4 and angles 0/45/90/135 deg.
* **Deep features:** 512-D pooled ResNet-18 activations, used frozen (with logistic regression) or fine-tuned.
* **Leakage control:** all standardisation sits inside a scikit-learn `Pipeline` and is re-fitted on the
  training fold only; the split is made before any preprocessing or augmentation.

## Evaluation
Accuracy, balanced accuracy, per-class precision, recall/sensitivity, specificity and F1, macro-averaged
across classes, with confusion matrices. ROC-AUC and PR-AUC are one-vs-rest and macro-averaged. Because the
slices of one subject are not independent, 95% confidence intervals come from a subject-level (cluster)
bootstrap (2,000 resamples), and subject-level accuracy is reported alongside slice-level accuracy.

## Limitations
* **Subjects are inferred, not given.** The dataset ships no patient IDs; the audit recovers 200 groups x 32
  slices with no mixed-label group, which is strong evidence of subject structure but not a verified
  identifier.
* **Small test set.** 31 test subjects give wide confidence intervals, and the original Moderate Demented
  class contributes only one test subject.
* **Labels and provenance are undocumented.** Scanner protocols, diagnostic criteria and demographics are
  unknown, there is no external validation, and the results may not transfer to other populations.
* **Class regrouping.** Merging to three classes changes the task relative to the 4-class results reported
  elsewhere.
* **Method scope.** 2D slices only, no 3D context, and no transformer backbone within the CPU budget.

## Dataset citation and licence
"Alzheimer MRI Disease Classification Dataset", Hugging Face `Falah/Alzheimer_MRI` (Apache-2.0 as declared
on the dataset card), a mirror of the widely used Kaggle 4-class Alzheimer MRI collection. Its original
provenance is described only informally (often attributed to OASIS); labels are treated as dataset-defined
categories, not verified diagnoses. Accessed 2026-12-03.

## What is (and is not) in this repository
**Committed:** all code in `src/`, `run_all.sh`, `requirements.txt`, every table, figure and prediction file in
`results/`, the report, the proposal, the literature review and the slides.

**Not committed**, and how each is produced:
* `models/` — the trained weights. `resnet18_finetune__split_subject.pt` alone is 45 MB and each `.pkl` is
  about 8 MB, so they are git-ignored. `./run_all.sh` retrains all four models from the pinned dataset
  revision; `src/train_cnn.py --scheme split_subject` alone rebuilds the model the demo uses.
* The whole `data/` folder — the decoded PNGs, the raw download, the cached features and `data/splits.csv`.
  `src/download_data.py`, `src/audit_data.py` (which writes `data/raw/manifest*.csv`), `src/make_splits.py`
  and `src/features.py` rebuild it, in that order and in about 2 h end to end, from the pinned dataset
  revision with `SEED = 42`.

The per-image probabilities and `*__runinfo.json` files in `results/predictions/` are committed, so the
reported metrics and figures can be checked without retraining anything.

## Live demo
```bash
cd src && python demo_predict.py            # random unseen-subject test slice
python demo_predict.py ../path/to/slice.png  # any 2D axial slice
```
Prints the class probabilities and writes `results/figures/demo_prediction.png` (image + Grad-CAM).
