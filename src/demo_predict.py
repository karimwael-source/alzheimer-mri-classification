"""Live demo: classify one MRI slice and save a Grad-CAM overlay.

Usage: python demo_predict.py path/to/slice.png [--scheme split_subject] [--out demo.png]
With no path, a random TEST image of the chosen scheme is used.
Output is for education only — not a diagnosis.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import config as C
from cnn_common import EVAL_TF, build_resnet18
from common import load_gray
from explain import GradCAM


def main(path, scheme, out):
    torch.set_num_threads(4)
    if path is None:
        df = pd.read_csv(C.SPLITS_CSV)
        row = df[df[scheme] == "test"].sample(1, random_state=np.random.randint(1e6)).iloc[0]
        path, truth = row.path, C.TASK_CLASSES[row.y]
    else:
        truth = "unknown"
    model = build_resnet18(pretrained=False)
    model.load_state_dict(torch.load(C.MODELS / f"resnet18_finetune__{scheme}.pt"))
    img = load_gray(path)
    cam, p = GradCAM(model, model.layer4)(EVAL_TF(Image.fromarray(img))[None])
    print(f"image: {path}\ntrue (dataset label): {truth}")
    for k in np.argsort(-p):
        print(f"  {C.TASK_CLASSES[k]:28s} {p[k]:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title(f"label: {truth}", fontsize=8)
    ax[1].imshow(img, cmap="gray"); ax[1].imshow(cam, cmap="jet", alpha=.45)
    ax[1].set_title(f"pred: {C.TASK_CLASSES[p.argmax()]} ({p.max():.2f})", fontsize=8)
    for a in ax:
        a.axis("off")
    fig.suptitle("Educational prototype - not a diagnosis", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--scheme", default="split_subject", choices=C.SPLIT_SCHEMES)
    ap.add_argument("--out", default=str(C.FIGURES / "demo_prediction.png"))
    a = ap.parse_args()
    main(a.path, a.scheme, a.out)
