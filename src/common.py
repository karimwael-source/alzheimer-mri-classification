"""Shared helpers: seeding, split loading, image loading, saving predictions."""
import json
import os
import platform
import random

import numpy as np
import pandas as pd
from PIL import Image

import config as C

PRED_DIR = C.RESULTS / "predictions"


def set_seed(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def load_split(scheme):
    df = pd.read_csv(C.SPLITS_CSV)
    df["split"] = df[scheme]
    return df


def load_gray(path):
    """Grayscale uint8 at native 128x128. Per-image min-max intensity normalisation to [0, 255]."""
    a = np.asarray(Image.open(C.ROOT / path).convert("L"), dtype=np.float32)
    if a.shape != (C.IMG_SIZE, C.IMG_SIZE):
        a = np.asarray(Image.fromarray(a).resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR), dtype=np.float32)
    lo, hi = a.min(), a.max()
    a = (a - lo) / (hi - lo + 1e-8) * 255.0
    return a.astype(np.uint8)


def save_predictions(df_part, proba, model_name, scheme, partition):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = df_part[["path", "subject_id", "cls", "y"]].copy().reset_index(drop=True)
    for k in range(proba.shape[1]):
        out[f"p{k}"] = proba[:, k]
    out["pred"] = proba.argmax(1)
    out.to_csv(PRED_DIR / f"{model_name}__{scheme}__{partition}.csv", index=False)
    return out


def save_run_info(model_name, scheme, info):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    import sklearn
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__}
    try:
        import torch, torchvision
        versions.update(torch=torch.__version__, torchvision=torchvision.__version__)
    except ImportError:
        pass
    info = dict(model=model_name, scheme=scheme, seed=C.SEED, versions=versions, **info)
    (PRED_DIR / f"{model_name}__{scheme}__runinfo.json").write_text(json.dumps(info, indent=2, default=str))
