"""Step 4a: handcrafted feature extraction (no fitting involved -> no leakage possible here).

Per image (native 128x128, min-max normalised):
  * intensity: 32-bin histogram of brain pixels + mean, std, skewness, kurtosis, 5 percentiles
  * LBP (uniform, P=8, R=1): 10-bin histogram for the whole image and for each cell of a 4x4 grid
    (the grid keeps coarse spatial information, e.g. ventricles vs cortex)
  * GLCM (Haralick): contrast, dissimilarity, homogeneity, energy, correlation, ASM
    at distances {1,2,4} x angles {0,45,90,135} on 32 grey levels
Scaling is NOT done here; it is fitted on the training partition inside the model pipeline.
Output: data/features_handcrafted.npz (X, path) aligned with splits.csv row order.
"""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

import config as C
from common import load_gray

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
GRID = 4


def feature_names():
    names = [f"hist_{i}" for i in range(C.HIST_BINS)]
    names += ["int_mean", "int_std", "int_skew", "int_kurt"] + [f"int_p{q}" for q in (5, 25, 50, 75, 95)]
    nb = C.LBP_P + 2
    names += [f"lbp_all_{i}" for i in range(nb)]
    names += [f"lbp_r{r}c{c}_{i}" for r in range(GRID) for c in range(GRID) for i in range(nb)]
    names += [f"glcm_{p}_d{d}_a{a}" for p in GLCM_PROPS for d in C.GLCM_DISTANCES for a in C.GLCM_ANGLES_DEG]
    return names


def extract(a):
    brain = a[a > 10].astype(np.float32)
    h, _ = np.histogram(brain, bins=C.HIST_BINS, range=(0, 255), density=True)
    stats = [brain.mean(), brain.std(), skew(brain), kurtosis(brain), *np.percentile(brain, [5, 25, 50, 75, 95])]

    lbp = local_binary_pattern(a, C.LBP_P, C.LBP_R, method="uniform")
    nb = C.LBP_P + 2
    lbp_all = np.bincount(lbp.astype(int).ravel(), minlength=nb) / lbp.size
    cell = a.shape[0] // GRID
    lbp_grid = []
    for r in range(GRID):
        for c in range(GRID):
            blk = lbp[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell].astype(int).ravel()
            lbp_grid.append(np.bincount(blk, minlength=nb) / blk.size)

    q = (a // 8).astype(np.uint8)  # 32 grey levels
    glcm = graycomatrix(q, C.GLCM_DISTANCES, np.deg2rad(C.GLCM_ANGLES_DEG), levels=32, symmetric=True, normed=True)
    g = [graycoprops(glcm, p).ravel() for p in GLCM_PROPS]
    return np.concatenate([h, stats, lbp_all, *lbp_grid, *g]).astype(np.float32)


def main():
    df = pd.read_csv(C.SPLITS_CSV)
    X = np.stack([extract(load_gray(p)) for p in df.path])
    names = feature_names()
    assert X.shape[1] == len(names), (X.shape, len(names))
    np.savez_compressed(C.ROOT / "data" / "features_handcrafted.npz", X=X, path=df.path.values, names=names)
    print("features:", X.shape)


if __name__ == "__main__":
    main()
