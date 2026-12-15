"""Step 7: explainability and error analysis for the fine-tuned ResNet-18.

1. Grad-CAM (Selvaraju et al., 2017) on layer4 (7x7 map, upsampled) for correct and incorrect
   TEST predictions of every class.
2. Occlusion sensitivity (16x16 patch, stride 8): drop in predicted-class probability, as a
   model-agnostic cross-check of Grad-CAM.
3. Artifact check: share of Grad-CAM mass that falls outside the brain mask (background / borders).
4. Sanity check (Adebayo et al., 2018): correlation between Grad-CAM of the trained model and of the
   same network with randomised layer4 + fc weights. High correlation would mean the map reflects
   image structure rather than what the model learned.
5. Class-average Grad-CAM over all test images.
Explanations are diagnostic aids for model inspection, NOT evidence of clinical reasoning.

Usage: python explain.py --scheme split_subject
"""
import argparse
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

import config as C
from cnn_common import EVAL_TF, build_resnet18
from common import PRED_DIR, load_gray, set_seed

NAME = "resnet18_finetune"


class GradCAM:
    def __init__(self, model, layer):
        self.model = model.eval()
        self.acts = self.grads = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, target=None):
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        target = logits.argmax(1).item() if target is None else target
        self.model.zero_grad()
        logits[0, target].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().numpy()
        return cam / (cam.max() + 1e-8), torch.softmax(logits, 1)[0].detach().numpy()


@torch.no_grad()
def occlusion(model, img, target, patch=16, stride=8):
    base = torch.softmax(model(EVAL_TF(Image.fromarray(img))[None]), 1)[0, target].item()
    heat = np.zeros((C.IMG_SIZE, C.IMG_SIZE)); cnt = np.zeros_like(heat)
    batch, pos = [], []
    for r in range(0, C.IMG_SIZE - patch + 1, stride):
        for c in range(0, C.IMG_SIZE - patch + 1, stride):
            a = img.copy(); a[r:r + patch, c:c + patch] = 0
            batch.append(EVAL_TF(Image.fromarray(a))); pos.append((r, c))
    probs = torch.cat([torch.softmax(model(torch.stack(batch[i:i + 64])), 1)[:, target]
                       for i in range(0, len(batch), 64)]).numpy()
    for (r, c), p in zip(pos, probs):
        heat[r:r + patch, c:c + patch] += base - p
        cnt[r:r + patch, c:c + patch] += 1
    return heat / np.maximum(cnt, 1)


def pick_examples(d, rng):
    ex = []
    for k in range(len(C.TASK_CLASSES)):
        for correct in (True, False):
            sub = d[(d.y == k) & ((d.pred == d.y) == correct)]
            if len(sub):
                ex.append(sub.iloc[rng.integers(len(sub))])
    return pd.DataFrame(ex)


def main(scheme):
    set_seed()
    torch.set_num_threads(4)
    model = build_resnet18(pretrained=False)
    model.load_state_dict(torch.load(C.MODELS / f"{NAME}__{scheme}.pt"))
    model.eval()
    cam = GradCAM(model, model.layer4)

    rnd = copy.deepcopy(model)
    g = torch.Generator().manual_seed(C.SEED)
    for p in list(rnd.layer4.parameters()) + list(rnd.fc.parameters()):
        with torch.no_grad():
            p.copy_(torch.randn(p.shape, generator=g) * p.std())
    cam_rnd = GradCAM(rnd, rnd.layer4)

    d = pd.read_csv(PRED_DIR / f"{NAME}__{scheme}__test.csv")
    rng = np.random.default_rng(C.SEED)
    ex = pick_examples(d, rng)

    # ---- figure: image | Grad-CAM | occlusion for correct + incorrect examples
    fig, axes = plt.subplots(len(ex), 3, figsize=(7.5, 2.4 * len(ex)))
    for i, (_, r) in enumerate(ex.iterrows()):
        img = load_gray(r.path)
        h, p = cam(EVAL_TF(Image.fromarray(img))[None])
        occ = occlusion(model, img, int(r.pred))
        status = "CORRECT" if r.pred == r.y else "WRONG"
        axes[i, 0].imshow(img, cmap="gray")
        axes[i, 0].set_title(f"true {C.TASK_SHORT[r.y]} | pred {C.TASK_SHORT[r.pred]} ({p[r.pred]:.2f}) {status}", fontsize=7)
        axes[i, 1].imshow(img, cmap="gray"); axes[i, 1].imshow(h, cmap="jet", alpha=.45)
        axes[i, 1].set_title("Grad-CAM (layer4)", fontsize=7)
        axes[i, 2].imshow(img, cmap="gray")
        axes[i, 2].imshow(occ, cmap="RdBu_r", alpha=.55, vmin=-abs(occ).max(), vmax=abs(occ).max())
        axes[i, 2].set_title("occlusion: prob. drop", fontsize=7)
        for a in axes[i]:
            a.axis("off")
    fig.suptitle(f"Explanations, ResNet-18 ({scheme}), test set", fontsize=9)
    fig.tight_layout(); fig.savefig(C.FIGURES / f"xai_examples__{scheme}.png", dpi=150); plt.close(fig)

    # ---- quantitative: outside-brain mass, sanity check, class-average maps
    sample = pd.concat([d[d.y == k].sample(min((d.y == k).sum(), 60), random_state=C.SEED)
                        for k in range(len(C.TASK_CLASSES))])
    rows, means = [], {k: [] for k in range(len(C.TASK_CLASSES))}
    for _, r in sample.iterrows():
        img = load_gray(r.path)
        x = EVAL_TF(Image.fromarray(img))[None]
        h, _ = cam(x, int(r.pred))
        h0, _ = cam_rnd(x, int(r.pred))
        mask = img > 10
        rows.append(dict(path=r.path, y=r.y, pred=r.pred, correct=r.y == r.pred,
                         cam_mass_outside_brain=h[~mask].sum() / (h.sum() + 1e-8),
                         background_area_fraction=(~mask).mean(),
                         spearman_vs_randomised=spearmanr(h.ravel(), h0.ravel())[0]))
        means[int(r.y)].append(h)
    q = pd.DataFrame(rows)
    q.to_csv(C.TABLES / f"xai_quantitative__{scheme}.csv", index=False)
    summ = q.groupby("correct")[["cam_mass_outside_brain", "background_area_fraction", "spearman_vs_randomised"]].mean()
    summ.to_csv(C.TABLES / f"xai_summary__{scheme}.csv")
    print(summ.round(3))

    fig, axes = plt.subplots(1, len(C.TASK_CLASSES), figsize=(9, 3))
    ref = load_gray(sample.path.iloc[0])
    for k, a in enumerate(axes):
        a.imshow(ref, cmap="gray", alpha=.6); a.imshow(np.mean(means[k], 0), cmap="jet", alpha=.5)
        a.set_title(f"mean Grad-CAM: {C.TASK_SHORT[k]}", fontsize=8); a.axis("off")
    fig.tight_layout(); fig.savefig(C.FIGURES / f"xai_class_mean__{scheme}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="split_subject", choices=C.SPLIT_SCHEMES)
    main(ap.parse_args().scheme)
