#!/usr/bin/env bash
# Reproduces every result in results/ from scratch (CPU: ~2 h, most of it ResNet-18 fine-tuning).
set -euo pipefail
cd "$(dirname "$0")/src"
python download_data.py                         # 1. download pinned dataset revision, decode PNGs
python audit_data.py                            # 2. integrity audit, duplicate/subject grouping, EDA figures
python make_splits.py                           # 3. subject-level (primary) + image-level (leakage demo) splits
python features.py                              # 4. LBP + GLCM + intensity features
for s in split_subject split_image; do
  python train_classical.py --scheme $s         # 5a. SVM, Random Forest
done
python train_deepfeat.py                        # 5b. frozen ResNet-18 embeddings + logistic regression
for s in split_subject split_image; do
  python train_cnn.py --scheme $s               # 5c. ResNet-18 fine-tuning
done
python evaluate.py                              # 6. metrics, CIs, confusion matrices, ROC, leakage figure
for s in split_subject split_image; do
  python explain.py --scheme $s                 # 7. Grad-CAM, occlusion, artifact + sanity checks
done
