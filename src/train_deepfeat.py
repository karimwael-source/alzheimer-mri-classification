"""Step 5b: deep features + classical classifier.

Frozen ImageNet ResNet-18 -> 512-d global-average-pooled embedding (no fine-tuning, no
augmentation) -> StandardScaler + multinomial Logistic Regression (balanced class weights).
C is tuned by 5-fold CV on the train partition (grouped by subject for the subject scheme).

Usage: python train_deepfeat.py   (extracts embeddings once, then fits both schemes)
"""
import pickle
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

import config as C
from cnn_common import EVAL_TF, MRIDataset, build_resnet18
from common import load_split, save_predictions, save_run_info, set_seed

NAME = "resnet18frozen_logreg"


@torch.no_grad()
def embed():
    path = C.ROOT / "data" / "features_resnet18_imagenet.npz"
    if path.exists():
        return np.load(path)["X"]
    df = load_split("split_subject")
    m = build_resnet18(pretrained=True)
    m.fc = torch.nn.Identity()
    m.eval()
    dl = DataLoader(MRIDataset(df, EVAL_TF), batch_size=64, num_workers=0)
    X = np.concatenate([m(x).numpy() for x, _ in dl])
    np.savez_compressed(path, X=X, path=df.path.values)
    return X


def main():
    set_seed()
    torch.set_num_threads(4)
    X = embed()
    for scheme in C.SPLIT_SCHEMES:
        df = load_split(scheme)
        y, g = df.y.values, df.subject_id.values
        m = {p: (df.split == p).values for p in ("train", "val", "test")}
        if scheme == "split_subject":
            cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED).split(X[m["train"]], y[m["train"]], g[m["train"]]))
        else:
            cv = list(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X[m["train"]], y[m["train"]]))
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))])
        gs = GridSearchCV(pipe, {"clf__C": [1e-3, 1e-2, 1e-1, 1]}, scoring="f1_macro", cv=cv, n_jobs=-1)
        t0 = time.time(); gs.fit(X[m["train"]], y[m["train"]]); tt = time.time() - t0
        for part in ("val", "test"):
            save_predictions(df[m[part]], gs.best_estimator_.predict_proba(X[m[part]]), NAME, scheme, part)
        blob = pickle.dumps(gs.best_estimator_)
        (C.MODELS / f"{NAME}__{scheme}.pkl").write_bytes(blob)
        save_run_info(NAME, scheme, dict(best_params=gs.best_params_, cv_macro_f1=gs.best_score_,
                                         train_time_s=tt, model_size_mb=(len(blob) + 44.7e6) / 1e6,
                                         note="size includes frozen ResNet-18 backbone (44.7 MB)"))
        print(f"[{scheme}] {NAME}: {gs.best_params_} cvF1={gs.best_score_:.3f}")


if __name__ == "__main__":
    main()
