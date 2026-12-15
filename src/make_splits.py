"""Step 3: build the train/val/test partitions (70/15/15) BEFORE any preprocessing or augmentation.

split_subject (primary): every image of an inferred subject (similarity group of 32 slices) goes to
one partition only. Stratified by the ORIGINAL 4-class label at subject level, so the two
Moderate subjects go to different partitions (1 train, 1 test).
split_image (leakage demo only): random stratified image-level split, ignoring subjects.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C


def subject_split(man, rng):
    subj = man.groupby("dup_group")["cls"].first()
    assign = {}
    for cls in C.CLASS_NAMES:
        ids = rng.permutation(subj[subj == cls].index.values)
        n = len(ids)
        n_tr = int(round(C.SPLIT_FRACTIONS[0] * n))
        n_va = int(round(C.SPLIT_FRACTIONS[1] * n))
        if n - n_tr - n_va < 1:            # always keep >= 1 subject in test
            n_va = max(0, n - n_tr - 1)
        for k, g in enumerate(ids):
            assign[g] = "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")
    return man.dup_group.map(assign)


def main():
    man = pd.read_csv(C.DATA_RAW / "manifest_audited.csv")
    rng = np.random.default_rng(C.SEED)
    df = man[["path", "cls", "orig_split", "dup_group"]].rename(columns={"dup_group": "subject_id"})
    df["y"] = df.cls.map(C.TASK_MAP)
    df["split_subject"] = subject_split(man, rng).values

    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=df.cls, random_state=C.SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=df.cls.values[rest], random_state=C.SEED)
    s = np.empty(len(df), dtype=object); s[tr], s[va], s[te] = "train", "val", "test"
    df["split_image"] = s
    df.to_csv(C.SPLITS_CSV, index=False)

    rows = []
    for scheme in C.SPLIT_SCHEMES:
        for part in ["train", "val", "test"]:
            d = df[df[scheme] == part]
            r = {"scheme": scheme, "partition": part, "images": len(d), "subjects": d.subject_id.nunique()}
            r.update({c: int((d.cls == c).sum()) for c in C.CLASS_NAMES})
            rows.append(r)
        tr_s = set(df[df[scheme] == "train"].subject_id)
        te_s = set(df[df[scheme] == "test"].subject_id)
        print(f"{scheme}: subjects shared by train and test = {len(tr_s & te_s)}")
    tab = pd.DataFrame(rows)
    tab.to_csv(C.TABLES / "split_summary.csv", index=False)
    print(tab.to_string(index=False))
    assert not set(df[df.split_subject == "train"].subject_id) & set(df[df.split_subject == "test"].subject_id)


if __name__ == "__main__":
    main()
