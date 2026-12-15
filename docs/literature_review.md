# Literature Review: MRI-based Alzheimer's Disease Classification

> **Verify before submitting.** Every reference below is a real, well-known publication, but check each
> citation (authors, venue, year, pages/DOI) against Google Scholar and add DOIs in your required citation
> style. 6 of the 16 papers were published in the last five years (2021–2026), above the minimum of 5.

## 1. MRI-based Alzheimer's classification with deep learning

Structural MRI records the gross atrophy that comes with Alzheimer's disease (AD): ventricles get larger, the
hippocampus and medial temporal lobe shrink, and the cortex thins. Large public cohorts made it possible to
learn these patterns from data. ADNI [1] supplies standardised longitudinal MRI with clinical and cognitive
labels, and OASIS [2] released cross-sectional MRI of non-demented and demented adults with Clinical Dementia
Rating (CDR) scores. Ebrahimighahnavieh et al. [3] reviewed 100+ deep-learning studies on neuroimaging for AD.
They describe a quick move from hand-engineered features to 2D/3D CNNs, and they point out that methods vary
widely across studies and that reported accuracies are hard to compare. Basaia et al. [4] showed that a CNN
trained on a single T1-weighted scan per subject can separate AD and converting MCI from controls when
evaluated on held-out subjects, including subjects from an independent cohort.

## 2. CNNs and transfer learning

Residual networks [5] make very deep CNNs trainable, and ImageNet-pretrained ResNets are the standard
backbone for transfer learning on small medical datasets. EfficientNet [6] scales width, depth and resolution
together and reaches similar accuracy with fewer parameters. Wen et al. [7] ran the most systematic study of
CNNs for AD classification: 2D-slice, 3D-patch, ROI and 3D-subject approaches, compared on ADNI, AIBL and
OASIS with a strict open-source pipeline. Two of their findings matter most here. First, **2D-slice models
with ImageNet transfer did no better than simpler approaches** once evaluation was done properly. Second,
**many published results were probably inflated by data leakage**.

## 3. Vision Transformers and attention

The Vision Transformer (ViT) [8] treats an image as a sequence of patches and applies self-attention. The
Swin Transformer [9] adds hierarchical, shifted-window attention, which suits dense, high-resolution inputs
better. Shamshad et al. [10] surveyed transformers in medical imaging. They found the models competitive,
especially when pre-trained at scale, but more data-hungry than CNNs on small datasets, which is the typical
situation in neuroimaging.

## 4. Explainable AI

Grad-CAM [11] weights the last convolutional feature maps by the gradient of the class score, which gives a
coarse map of the regions that drove a prediction. LIME [12] fits local surrogate models, and SHAP [13]
assigns feature attributions based on Shapley values. These methods have known limits. Adebayo et al. [14]
showed that some saliency maps hardly change when model weights are randomised, so a plausible-looking map
does not prove the model has learned anything meaningful. Rudin [15] argues that post-hoc explanations of
black boxes can mislead in high-stakes decisions.

## 5. Data leakage, shortcut learning and generalisation

Yagis et al. [16] showed for 2D-CNN brain-MRI classification, including on OASIS-derived data, that splitting
**slices** rather than **subjects** into train and test inflates accuracy dramatically. Accuracy fell to
near-chance levels once the split was done by subject. Wen et al. [7] found the same problem in a large share
of the AD literature they reviewed. DeGrave et al. [17] showed that high-accuracy COVID-19 radiograph
classifiers relied on dataset-specific shortcuts (text markers, positioning) instead of pathology, which is
exactly what explainability analysis should check for. Varoquaux and Cheplygina [18] list common
methodological failures in medical imaging ML, such as small test sets, ignored variance and leakage, and
recommend reporting confidence intervals and subject-level splits.

## 6. Feature-based baselines

Before deep learning, texture descriptors were the main tools for MRI tissue characterisation: Local Binary
Patterns [19] and Haralick's Gray-Level Co-occurrence features [20]. They are cheap and interpretable, and with
an SVM they make a sensible non-deep baseline.

## 7. Research gap and motivation

Public 2D Alzheimer MRI datasets (such as the 4-class Kaggle "Alzheimer MRI" collection used here) are widely
used, and many notebooks and papers report accuracies above 95% on them. These datasets usually come
**without subject identifiers**, and the papers usually split **at image level**. Following [7] and [16], we
expect such numbers to measure memorisation of individual brains, not generalisation to new patients. Our gap
and research question are therefore:

> *On a public slice-level Alzheimer MRI dataset without subject IDs, can subject structure be recovered from
> the images themselves, and how much do (a) handcrafted-feature models and (b) transfer-learned CNNs lose
> when evaluated on unseen subjects instead of unseen slices? What do explanation maps show about what the
> models rely on?*

This motivates comparing an LBP/GLCM + SVM baseline with ResNet-18 transfer learning **under identical
partitions**, with each model evaluated under a leakage-aware split and a naive split.

## Summary table

| # | Study | Year | Topic | Key point for this project |
|---|-------|------|-------|---------------------------|
| 1 | Jack et al., ADNI | 2008 | Dataset | Standardised MRI + clinical labels |
| 2 | Marcus et al., OASIS | 2007 | Dataset | CDR-labelled cross-sectional MRI |
| 3 | Ebrahimighahnavieh et al. | 2020 | Review | DL for AD; methods vary widely |
| 4 | Basaia et al. | 2019 | CNN | Single-scan CNN; independent-cohort test |
| 5 | He et al., ResNet | 2016 | CNN | Backbone used here |
| 6 | Tan & Le, EfficientNet | 2019 | CNN | Efficient alternative backbone |
| 7 | Wen et al. | 2020 | CNN / leakage | Reproducible evaluation; leakage common |
| 8 | Dosovitskiy et al., ViT | **2021** | Transformer | Patch-based self-attention |
| 9 | Liu et al., Swin | **2021** | Transformer | Hierarchical attention |
| 10 | Shamshad et al. | **2023** | Transformer review | Data-hungry on small medical sets |
| 11 | Selvaraju et al., Grad-CAM | 2017 | XAI | Method used here |
| 12 | Ribeiro et al., LIME | 2016 | XAI | Local surrogate explanations |
| 13 | Lundberg & Lee, SHAP | 2017 | XAI | Shapley attributions |
| 14 | Adebayo et al. | 2018 | XAI critique | Saliency sanity checks (used here) |
| 15 | Rudin | 2019 | XAI critique | Limits of post-hoc explanations |
| 16 | Yagis et al. | **2021** | Leakage | Slice-level split inflates accuracy |
| 17 | DeGrave et al. | **2021** | Shortcuts | Models exploit dataset artifacts |
| 18 | Varoquaux & Cheplygina | **2022** | Methodology | Failures and recommendations |
| 19 | Ojala et al., LBP | 2002 | Features | Texture baseline |
| 20 | Haralick et al., GLCM | 1973 | Features | Texture baseline |

## References

1. C. R. Jack Jr. et al., "The Alzheimer's Disease Neuroimaging Initiative (ADNI): MRI methods," *Journal of Magnetic Resonance Imaging*, 27(4), 685–691, 2008.
2. D. S. Marcus et al., "Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in young, middle aged, nondemented, and demented older adults," *Journal of Cognitive Neuroscience*, 19(9), 1498–1507, 2007.
3. A. Ebrahimighahnavieh, S. Luo, R. Chiong, "Deep learning to detect Alzheimer's disease from neuroimaging: A systematic literature review," *Computer Methods and Programs in Biomedicine*, 187, 105242, 2020.
4. S. Basaia et al., "Automated classification of Alzheimer's disease and mild cognitive impairment using a single MRI and deep neural networks," *NeuroImage: Clinical*, 21, 101645, 2019.
5. K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016.
6. M. Tan, Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," *ICML*, 2019.
7. J. Wen et al., "Convolutional neural networks for classification of Alzheimer's disease: Overview and reproducible evaluation," *Medical Image Analysis*, 63, 101694, 2020.
8. A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," *ICLR*, 2021.
9. Z. Liu et al., "Swin Transformer: Hierarchical vision transformer using shifted windows," *ICCV*, 2021.
10. F. Shamshad et al., "Transformers in medical imaging: A survey," *Medical Image Analysis*, 88, 102802, 2023.
11. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," *ICCV*, 2017.
12. M. T. Ribeiro, S. Singh, C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," *KDD*, 2016.
13. S. M. Lundberg, S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
14. J. Adebayo et al., "Sanity checks for saliency maps," *NeurIPS*, 2018.
15. C. Rudin, "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead," *Nature Machine Intelligence*, 1, 206–215, 2019.
16. E. Yagis et al., "Effect of data leakage in brain MRI classification using 2D convolutional neural networks," *Scientific Reports*, 11, 22544, 2021.
17. A. J. DeGrave, J. D. Janizek, S.-I. Lee, "AI for radiographic COVID-19 detection selects shortcuts over signal," *Nature Machine Intelligence*, 3, 610–619, 2021.
18. G. Varoquaux, V. Cheplygina, "Machine learning for medical imaging: methodological failures and recommendations for the future," *npj Digital Medicine*, 5, 48, 2022.
19. T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE TPAMI*, 24(7), 971–987, 2002.
20. R. M. Haralick, K. Shanmugam, I. Dinstein, "Textural features for image classification," *IEEE Trans. Systems, Man, and Cybernetics*, SMC-3(6), 610–621, 1973.
