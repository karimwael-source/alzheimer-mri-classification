"""Step 5a: classical ML on handcrafted features (LBP + GLCM + intensity).

Models: RBF-SVM and Random Forest, class_weight='balanced' for imbalance.
Leakage control: StandardScaler lives inside the Pipeline, so it is re-fitted on each training
fold only. Hyperparameters are chosen by 5-fold cross-validation on the TRAIN partition
(GroupKFold by subject for the subject scheme; plain StratifiedKFold for the naive image scheme,
reproducing the naive practice). The validation partition is used only to report, and the
test partition only once at the end.

Usage: python train_classical.py --scheme split_subject|split_image
"""
import argparse
import pickle
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config as C
from common import load_split, save_predictions, save_run_info, set_seed

MODELS = {
    "lbpglcm_svm": (
        Pipeline([("scale", StandardScaler()),
                  ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=C.SEED))]),
        {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 1e-3, 1e-4]},
    ),
    "lbpglcm_rf": (
        Pipeline([("scale", StandardScaler()),
                  ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                                 random_state=C.SEED, n_jobs=-1))]),
        {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 5]},
    ),
}


def main(scheme):
    set_seed()
    df = load_split(scheme)
    feats = np.load(C.ROOT / "data" / "features_handcrafted.npz", allow_pickle=True)
    assert (feats["path"] == df.path.values).all()
    X, y, groups = feats["X"], df.y.values, df.subject_id.values
    m = {p: (df.split == p).values for p in ("train", "val", "test")}

    if scheme == "split_subject":
        cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED).split(X[m["train"]], y[m["train"]], groups[m["train"]]))
    else:
        cv = list(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X[m["train"]], y[m["train"]]))

    for name, (pipe, grid) in MODELS.items():
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
        t0 = time.time()
        gs.fit(X[m["train"]], y[m["train"]])
        train_time = time.time() - t0
        model = gs.best_estimator_
        out = {}
        for part in ("val", "test"):
            t0 = time.time()
            proba = model.predict_proba(X[m[part]])
            out[part] = time.time() - t0
            save_predictions(df[m[part]], proba, name, scheme, part)
        val_f1 = f1_score(y[m["val"]], model.predict(X[m["val"]]), average="macro")
        blob = pickle.dumps(model)
        (C.MODELS / f"{name}__{scheme}.pkl").write_bytes(blob)
        save_run_info(name, scheme, dict(
            best_params=gs.best_params_, cv_macro_f1=gs.best_score_, val_macro_f1=val_f1,
            cv="StratifiedGroupKFold(5) by subject" if scheme == "split_subject" else "StratifiedKFold(5)",
            n_features=X.shape[1], train_time_s=train_time,
            inference_ms_per_image=1000 * out["test"] / m["test"].sum(),
            model_size_mb=len(blob) / 1e6))
        print(f"[{scheme}] {name}: best={gs.best_params_} cvF1={gs.best_score_:.3f} valF1={val_f1:.3f} ({train_time:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="split_subject", choices=C.SPLIT_SCHEMES)
    main(ap.parse_args().scheme)
