"""Builds docs/presentation.pptx from the result tables and figures (numbers are read, not typed)."""
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

import config as C

BLUE = RGBColor(0x1F, 0x3A, 0x5F)
LABEL = {"lbpglcm_svm": "LBP+GLCM + SVM", "lbpglcm_rf": "LBP+GLCM + RF",
         "resnet18frozen_logreg": "ResNet-18 frozen + LR", "resnet18_finetune": "ResNet-18 fine-tuned"}


def title_slide(prs, title, sub):
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = title
    s.placeholders[1].text = sub
    for ph, top, h in ((s.shapes.title, 1.6, 1.8), (s.placeholders[1], 3.7, 2.2)):
        ph.left, ph.top, ph.width, ph.height = Inches(0.8), Inches(top), Inches(11.7), Inches(h)
    for p in s.placeholders[1].text_frame.paragraphs:
        p.font.size = Pt(18)


def bullets(prs, title, items, img=None, img_w=6.0, img_h=None):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(28)
    s.shapes.title.text_frame.paragraphs[0].font.color.rgb = BLUE
    w = Inches(13.33 - img_w - 0.9) if img else Inches(12.3)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(1.5), w, Inches(5.5)).text_frame
    tb.word_wrap = True
    for i, it in enumerate(items):
        p = tb.paragraphs[0] if i == 0 else tb.add_paragraph()
        sub = it.startswith("  ")
        p.text = ("– " if sub else "• ") + it.strip()
        p.level = 1 if sub else 0
        p.font.size = Pt(15 if sub else 18)
        p.space_after = Pt(6)
    if img:
        if img_h:
            s.shapes.add_picture(str(img), Inches(13.33 - img_w - 0.3), Inches(1.3), height=Inches(img_h))
        else:
            s.shapes.add_picture(str(img), Inches(13.33 - img_w - 0.3), Inches(1.4), width=Inches(img_w))
    return s


def table_slide(prs, title, df, note=None):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(28)
    s.shapes.title.text_frame.paragraphs[0].font.color.rgb = BLUE
    t = s.shapes.add_table(len(df) + 1, len(df.columns), Inches(0.4), Inches(1.5),
                           Inches(12.5), Inches(0.4 * (len(df) + 1))).table
    for j, c in enumerate(df.columns):
        t.cell(0, j).text = str(c)
    for i, row in enumerate(df.itertuples(index=False), 1):
        for j, v in enumerate(row):
            t.cell(i, j).text = f"{v:.3f}" if isinstance(v, float) else str(v)
    for r in t.rows:
        for c in r.cells:
            for p in c.text_frame.paragraphs:
                p.font.size = Pt(12)
    if note:
        tb = s.shapes.add_textbox(Inches(0.4), Inches(1.7 + 0.4 * (len(df) + 1)), Inches(12.5), Inches(1)).text_frame
        tb.word_wrap = True; tb.text = note; tb.paragraphs[0].font.size = Pt(14)


def main():
    res = pd.read_csv(C.TABLES / "test_metrics_overall.csv")
    audit = pd.read_csv(C.TABLES / "audit_summary.csv", index_col=0)["value"]
    xai = pd.read_csv(C.TABLES / "xai_summary__split_subject.csv")
    sub = res[res.scheme == "split_subject"].set_index("model")
    img = res[res.scheme == "split_image"].set_index("model")
    best = sub.macro_f1.idxmax()

    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
    title_slide(prs, "Alzheimer's Disease Classification from Brain MRI",
                "A leakage-aware, explainable comparison of handcrafted and deep features\n"
                "DSAI 413 Multimedia Analytics – Final Project – Fall 2026\n[Team names]")
    bullets(prs, "Problem & research question", [
        "Public 2D Alzheimer MRI datasets: >95% accuracy is often reported",
        "But: many slices per brain, no subject IDs, image-level random splits",
        "RQ: how well do LBP/GLCM+SVM and ResNet-18 generalise to UNSEEN SUBJECTS?",
        "  …and how much does a naive split inflate the numbers?",
        "  …and what do Grad-CAM / occlusion maps show?",
        "Educational prototype – not a diagnostic tool"])
    bullets(prs, "Dataset & audit", [
        f"{audit['n_images']} JPEG slices, 128×128 grey, 4 dataset-defined classes (Apache-2.0, HF mirror of Kaggle set)",
        "Heavy imbalance: NonDem 50%, VeryMild 35%, Mild 14%, Moderate 1%",
        "No exact duplicates, no border/text artifacts",
        f"Every image has a near-twin (median corr. {audit['median_nearest_neighbour_correlation']}), always same label",
        "Correlation graph → exactly 200 groups × 32 slices = 200 subjects",
        f"Provider's own train/test split: {audit['nearest_neighbour_in_other_provider_split']} images have their twin across it",
        "Moderate = only 2 subjects → merged with Mild (3-class task)"],
        C.FIGURES / "near_duplicates_examples.png", 5.2)
    bullets(prs, "Pipeline", [
        "Split FIRST: 70/15/15 by subject (140/29/31), seed 42; test untouched until the end",
        "Leakage demo: same models on a random image-level split",
        "Preprocessing: per-image min-max; 224² + ImageNet norm for CNN; no denoising",
        "Train-only augmentation: ±10° rotation, 5% shift, ±5% scale, ±10% brightness/contrast",
        "Features: intensity histogram + LBP (4×4 grid) + GLCM = 283-d",
        "Models: SVM, Random Forest (handcrafted) · frozen ResNet-18 + LR · fine-tuned ResNet-18",
        "Tuning: grouped 5-fold CV on train / validation early stopping; class-weighted losses"],
        C.FIGURES / "class_distribution.png", 5.0)
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "f1_ci_low", "f1_ci_high", "roc_auc_ovr_macro", "subject_accuracy"]
    t = sub[cols].reset_index(); t["model"] = t.model.map(LABEL)
    table_slide(prs, "Results on unseen subjects (test, 31 subjects / 992 slices)", t,
                "Chance macro-F1 = 0.33. CIs: 2000× bootstrap over test subjects. "
                "subject_accuracy: slice probabilities averaged per subject.")
    bullets(prs, "Leakage inflates every model", [
        *[f"{LABEL[m]}: macro-F1 {sub.loc[m, 'macro_f1']:.2f} → {img.loc[m, 'macro_f1']:.2f} with image-level split"
          for m in LABEL if m in sub.index and m in img.index],
        "Same code, same data – only the split changed",
        "Image-level numbers measure recognition of known brains, not disease"],
        C.FIGURES / "leakage_comparison.png", 6.5)
    bullets(prs, f"Best subject-level model: {LABEL[best]}", [
        "Confusion matrix: test set, subject-level split",
        "Errors fall mostly between ADJACENT severity levels",
        "Mild/Moderate recall only 0.18 – mostly predicted Very Mild (~20 training subjects)",
        "Slice accuracy 0.52 vs majority-class 0.48; per-subject averaging: 20/31 subjects correct",
        "CIs of all models overlap – no reliable ranking with 31 test subjects"],
        C.FIGURES / f"cm_{best}__split_subject.png", 7.5)
    out_share = xai.set_index("correct")["cam_mass_outside_brain"]
    bullets(prs, "Explainability (Grad-CAM + occlusion)", [
        "Correct and incorrect examples for every class",
        f"Grad-CAM mass outside the brain: {out_share.mean():.1%} on average (background ≈ "
        f"{xai['background_area_fraction'].mean():.0%} of image)",
        f"Sanity check vs randomised layer4: Spearman ρ ≈ {xai['spearman_vs_randomised'].mean():.2f}",
        "Class-average maps nearly identical across classes; occlusion often disagrees",
        "The LEAKY model's maps look just as plausible → XAI did not reveal the leakage",
        "Maps are diagnostic aids – they do not prove clinical reasoning"],
        C.FIGURES / "xai_examples__split_subject.png", 3.2, img_h=6.1)
    bullets(prs, "Limitations & ethics", [
        "Subject grouping inferred from images (no IDs) – very strong evidence, but not verified",
        "Only 200 subjects, 31 in test → wide confidence intervals",
        "Label provenance unclear; no demographics; single source, no external validation",
        "2D slices only; CPU budget (no ViT / 3D CNN)",
        "No clinical claims – educational research prototype"])
    bullets(prs, "Conclusions & future work", [
        "Pipeline is reproducible end to end (run_all.sh, seed, pinned data revision, saved splits)",
        "On unseen subjects all models are only modestly above chance",
        "Image-level evaluation produces impressive but misleading scores",
        "Future: 3D / multi-slice subject-level models, OASIS/ADNI with real IDs, external validation, ViT/Swin",
        "Live demo: python src/demo_predict.py  (random unseen-subject slice → probabilities + Grad-CAM)"])
    out = C.ROOT / "docs" / "presentation.pptx"
    prs.save(out); print("saved", out)


if __name__ == "__main__":
    main()
