"""Step 6: evaluation of every saved prediction file (held-out TEST partition).

Metrics
  overall : accuracy, balanced accuracy, macro & weighted precision/recall/F1,
            ROC-AUC (one-vs-rest, macro average of per-class AUCs),
            PR-AUC (one-vs-rest average precision, macro average)
  per class: precision, recall (= sensitivity), specificity, F1, support
            specificity_k = TN_k / (TN_k + FP_k), computed one-vs-rest from the confusion matrix
  uncertainty: 95% CI by subject-level (cluster) bootstrap, 2000 resamples of test subjects,
            because slices of one subject are not independent
  subject level: probabilities averaged over a subject's slices -> one prediction per subject
Outputs: results/tables/*.csv, results/figures/cm_*.png, roc_*.png, leakage_comparison.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

import config as C
from common import PRED_DIR

MODEL_LABELS = {"lbpglcm_svm": "LBP+GLCM + SVM", "lbpglcm_rf": "LBP+GLCM + RandomForest",
                "resnet18frozen_logreg": "ResNet-18 frozen + LogReg",
                "resnet18_finetune": "ResNet-18 fine-tuned"}
SCHEME_LABELS = {"split_subject": "subject-level split", "split_image": "image-level split (leaky)"}
K = len(C.TASK_CLASSES)


def overall(y, P):
    pred = P.argmax(1)
    Y = label_binarize(y, classes=range(K))
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_precision=p, macro_recall=r, macro_f1=f,
                weighted_f1=f1_score(y, pred, average="weighted"),
                roc_auc_ovr_macro=roc_auc_score(Y, P, average="macro"),
                pr_auc_ovr_macro=average_precision_score(Y, P, average="macro"))


def per_class(y, P):
    pred = P.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(K))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    rows = []
    for k in range(K):
        tp = cm[k, k]; fp = cm[:, k].sum() - tp; fn = cm[k].sum() - tp; tn = cm.sum() - tp - fp - fn
        rows.append(dict(cls=C.TASK_CLASSES[k], precision=p[k], recall_sensitivity=r[k],
                         specificity=tn / (tn + fp), f1=f[k], support=int(s[k])))
    return pd.DataFrame(rows), cm


def bootstrap_ci(d, n=2000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    subj = d.subject_id.unique()
    by = {s: idx for s, idx in d.groupby("subject_id").indices.items()}
    y, pred = d.y.values, d.pred.values
    acc, f1 = [], []
    for _ in range(n):
        idx = np.concatenate([by[s] for s in rng.choice(subj, len(subj), replace=True)])
        acc.append((y[idx] == pred[idx]).mean())
        f1.append(f1_score(y[idx], pred[idx], average="macro", labels=range(K), zero_division=0))
    q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
    return q(acc), q(f1)


def subject_level(d):
    pc = [f"p{k}" for k in range(K)]
    s = d.groupby("subject_id").agg(y=("y", "first"), **{c: (c, "mean") for c in pc})
    pred = s[pc].values.argmax(1)
    return dict(subjects=len(s), subject_accuracy=(pred == s.y.values).mean(),
                subject_macro_f1=f1_score(s.y, pred, average="macro", labels=range(K), zero_division=0))


def plot_cm(cm, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    norm = cm / cm.sum(1, keepdims=True)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=C.TASK_SHORT, yticklabels=C.TASK_SHORT)
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", cbar=False, vmin=0, vmax=1, ax=axes[1],
                xticklabels=C.TASK_SHORT, yticklabels=C.TASK_SHORT)
    axes[0].set_title("counts"); axes[1].set_title("row-normalised (recall)")
    for a in axes:
        a.set_xlabel("predicted"); a.set_ylabel("true")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_roc(y, P, title, path):
    Y = label_binarize(y, classes=range(K))
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for k in range(K):
        fpr, tpr, _ = roc_curve(Y[:, k], P[:, k])
        ax.plot(fpr, tpr, label=f"{C.TASK_SHORT[k]} (AUC={roc_auc_score(Y[:, k], P[:, k]):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    rows, pcs, eff = [], [], []
    for f in sorted(PRED_DIR.glob("*__test.csv")):
        model, scheme, _ = f.stem.split("__")
        d = pd.read_csv(f)
        P = d[[f"p{k}" for k in range(K)]].values
        o = overall(d.y.values, P)
        (alo, ahi), (flo, fhi) = bootstrap_ci(d)
        o.update(acc_ci_low=alo, acc_ci_high=ahi, f1_ci_low=flo, f1_ci_high=fhi, **subject_level(d))
        v = pd.read_csv(PRED_DIR / f"{model}__{scheme}__val.csv")
        o["val_macro_f1"] = f1_score(v.y, v.pred, average="macro")
        rows.append(dict(model=model, scheme=scheme, n_test=len(d), **o))
        pc, cm = per_class(d.y.values, P)
        pc.insert(0, "scheme", scheme); pc.insert(0, "model", model)
        pcs.append(pc)
        title = f"{MODEL_LABELS.get(model, model)} | {SCHEME_LABELS[scheme]} | test"
        plot_cm(cm, title, C.FIGURES / f"cm_{model}__{scheme}.png")
        plot_roc(d.y.values, P, title, C.FIGURES / f"roc_{model}__{scheme}.png")
        info = json.loads((PRED_DIR / f"{model}__{scheme}__runinfo.json").read_text())
        eff.append(dict(model=model, scheme=scheme, train_time_s=info.get("train_time_s"),
                        inference_ms_per_image=info.get("inference_ms_per_image"),
                        model_size_mb=info.get("model_size_mb"),
                        hyperparameters=info.get("best_params") or info.get("hyperparameters", {}).get("lr_backbone") and
                        f"best_epoch={info.get('best_epoch')}"))

    res = pd.DataFrame(rows)
    res.round(4).to_csv(C.TABLES / "test_metrics_overall.csv", index=False)
    pd.concat(pcs).round(4).to_csv(C.TABLES / "test_metrics_per_class.csv", index=False)
    pd.DataFrame(eff).round(3).to_csv(C.TABLES / "efficiency.csv", index=False)
    cols = ["model", "scheme", "accuracy", "balanced_accuracy", "macro_f1", "f1_ci_low", "f1_ci_high",
            "roc_auc_ovr_macro", "pr_auc_ovr_macro", "subject_accuracy"]
    print(res[cols].round(3).to_string(index=False))

    # leakage comparison figure
    piv = res.pivot(index="model", columns="scheme", values="macro_f1")
    lo = res.pivot(index="model", columns="scheme", values="f1_ci_low")
    hi = res.pivot(index="model", columns="scheme", values="f1_ci_high")
    order = [m for m in MODEL_LABELS if m in piv.index]
    x = np.arange(len(order)); wd = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (sc, col) in enumerate([("split_subject", "#4C72B0"), ("split_image", "#DD8452")]):
        if sc not in piv:
            continue
        vals = piv.loc[order, sc].values
        err = np.vstack([vals - lo.loc[order, sc].values, hi.loc[order, sc].values - vals])
        ax.bar(x + (i - .5) * wd, vals, wd, yerr=err, capsize=3, color=col, label=SCHEME_LABELS[sc])
        for xi, v in zip(x + (i - .5) * wd, vals):
            ax.text(xi, v + .03, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([MODEL_LABELS[m] for m in order], fontsize=8)
    ax.set_ylabel("test macro-F1 (95% subject-bootstrap CI)"); ax.set_ylim(0, 1.1)
    ax.axhline(1 / 3, color="grey", ls=":", lw=1); ax.text(x[-1] + .45, 1 / 3 + .01, "chance", fontsize=7, color="grey")
    ax.legend(loc="upper left", fontsize=8); ax.set_title("Same models, same data: effect of slice-level leakage")
    fig.tight_layout(); fig.savefig(C.FIGURES / "leakage_comparison.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
