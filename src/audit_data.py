"""Step 2: dataset audit (mandatory integrity rules).

Checks class counts, image dimensions/formats, exact duplicates, near-duplicates,
duplicates that cross class labels, intensity statistics and visible artifacts
(non-black borders, very dark/bright or empty images). Writes figures and tables.
"""
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import config as C


def unit_vectors(paths, size=64):
    """Each image -> zero-mean, unit-norm vector, so a dot product is Pearson correlation."""
    X = np.stack([np.asarray(Image.open(C.ROOT / p).convert("L").resize((size, size), Image.BILINEAR),
                             dtype=np.float32).ravel() for p in paths])
    X -= X.mean(1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


def main():
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(C.DATA_RAW / "manifest.csv")

    md5s, means, stds, border, fg = [], [], [], [], []
    for p in man.path:
        a = np.asarray(Image.open(C.ROOT / p).convert("L"))
        md5s.append(hashlib.md5(a.tobytes()).hexdigest())
        means.append(a.mean()); stds.append(a.std())
        b = np.concatenate([a[:3].ravel(), a[-3:].ravel(), a[:, :3].ravel(), a[:, -3:].ravel()])
        border.append(b.mean())
        fg.append((a > 10).mean())
    man["md5"] = md5s
    man["mean"], man["std"], man["border_mean"], man["fg_frac"] = means, stds, border, fg

    # ---- exact duplicates
    grp = man.groupby("md5")
    man["exact_dup_group_size"] = grp["md5"].transform("size")
    cross = grp["cls"].nunique()
    n_exact_groups = int((grp.size() > 1).sum())
    n_exact_imgs = int((man.exact_dup_group_size > 1).sum())
    n_cross_label = int((cross > 1).sum())

    # ---- near duplicates: pixel correlation graph (64x64), connected components
    X = unit_vectors(man.path.values)
    S = X @ X.T
    np.fill_diagonal(S, -1)
    nn_sim, nn_idx = S.max(1), S.argmax(1)
    cls_arr, split_arr = man.cls.values, man.orig_split.values
    man["nn_corr"] = nn_sim
    n_comp, comp = connected_components(csr_matrix(S >= C.NEAR_DUP_CORR), directed=False)
    man["dup_group"] = comp
    gsize = man.groupby("dup_group")["dup_group"].transform("size")
    labels_per_group = man.groupby("dup_group")["cls"].nunique()
    near_cross = int((cls_arr != cls_arr[nn_idx]).sum())
    nn_cross_split = int((split_arr != split_arr[nn_idx]).sum())
    n_near_imgs = int((gsize > 1).sum())

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(nn_sim, bins=60, color="#4C72B0")
    ax.axvline(C.NEAR_DUP_CORR, color="r", ls="--", label=f"group threshold {C.NEAR_DUP_CORR}")
    ax.set_xlabel("correlation with nearest other image"); ax.set_ylabel("images"); ax.legend()
    ax.set_title("Every image has a near-identical neighbour")
    fig.tight_layout(); fig.savefig(C.FIGURES / "nearest_neighbour_similarity.png", dpi=150); plt.close(fig)

    man.to_csv(C.DATA_RAW / "manifest_audited.csv", index=False)

    # ---- tables
    counts = man.groupby("cls").agg(n=("path", "size"), mean_intensity=("mean", "mean"),
                                    std_intensity=("std", "mean"),
                                    brain_fraction=("fg_frac", "mean")).reindex(C.CLASS_NAMES)
    counts["percent"] = 100 * counts.n / counts.n.sum()
    counts.round(3).to_csv(C.TABLES / "class_distribution.csv")

    summary = {
        "n_images": len(man),
        "formats": "; ".join(f"{k}:{v}" for k, v in man.orig_format.value_counts().items()),
        "modes": "; ".join(f"{k}:{v}" for k, v in man["mode"].value_counts().items()),
        "sizes": "; ".join(f"{w}x{hh}:{n}" for (w, hh), n in man.groupby(["width", "height"]).size().items()),
        "exact_duplicate_groups": n_exact_groups,
        "images_in_exact_duplicate_groups": n_exact_imgs,
        "exact_duplicate_groups_with_conflicting_labels": n_cross_label,
        "median_nearest_neighbour_correlation": round(float(np.median(nn_sim)), 4),
        "min_nearest_neighbour_correlation": round(float(nn_sim.min()), 4),
        "nearest_neighbour_has_different_label": near_cross,
        "nearest_neighbour_in_other_provider_split": nn_cross_split,
        "similarity_groups(corr>=%.2f)" % C.NEAR_DUP_CORR: int(n_comp),
        "group_sizes": "; ".join(f"{k}:{v}" for k, v in man.groupby("dup_group").size().value_counts().items()),
        "groups_with_mixed_labels": int((labels_per_group > 1).sum()),
        "groups_per_class": "; ".join(f"{k}:{v}" for k, v in man.groupby("cls")["dup_group"].nunique().items()),
        "images_with_nonblack_border(mean>10)": int((man.border_mean > 10).sum()),
        "near_empty_images(fg<5%)": int((man.fg_frac < 0.05).sum()),
        "patient_identifiers_available": "no",
    }
    pd.Series(summary).to_csv(C.TABLES / "audit_summary.csv", header=["value"])
    for k, v in summary.items():
        print(f"{k:55s} {v}")
    print(counts.round(3))

    # ---- figures
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(C.SHORT_NAMES, counts.n.values, color="#4C72B0")
    for i, n in enumerate(counts.n.values):
        ax.text(i, n, str(n), ha="center", va="bottom")
    ax.set_ylabel("images"); ax.set_title("Class distribution (full dataset)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "class_distribution.png", dpi=150); plt.close(fig)

    rng = np.random.default_rng(C.SEED)
    fig, axes = plt.subplots(4, 6, figsize=(10, 7))
    for r, cls in enumerate(C.CLASS_NAMES):
        sub = man[man.cls == cls].path.values
        for c, p in enumerate(rng.choice(sub, 6, replace=False)):
            axes[r, c].imshow(Image.open(C.ROOT / p), cmap="gray")
            axes[r, c].axis("off")
        axes[r, 0].set_title(cls, loc="left", fontsize=9)
    fig.suptitle("Representative images per class"); fig.tight_layout()
    fig.savefig(C.FIGURES / "sample_grid.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    for ax, cls in zip(axes, C.CLASS_NAMES):
        stack = np.stack([np.asarray(Image.open(C.ROOT / p), dtype=np.float32)
                          for p in man[man.cls == cls].path.values])
        ax.imshow(stack.mean(0), cmap="magma"); ax.set_title(f"mean: {cls}", fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(C.FIGURES / "mean_image_per_class.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for cls, s in zip(C.CLASS_NAMES, C.SHORT_NAMES):
        ax.hist(man[man.cls == cls]["mean"], bins=40, alpha=.5, density=True, label=s)
    ax.set_xlabel("mean pixel intensity"); ax.legend(); ax.set_title("Per-image mean intensity by class")
    fig.tight_layout(); fig.savefig(C.FIGURES / "intensity_by_class.png", dpi=150); plt.close(fig)

    # example near-duplicate groups
    groups = [man[man.cls == c].dup_group.iloc[0] for c in C.CLASS_NAMES]
    if groups:
        fig, axes = plt.subplots(len(groups), 4, figsize=(8, 2.2 * len(groups)), squeeze=False)
        for r, g in enumerate(groups):
            sub = man[man.dup_group == g].iloc[::8].head(4)
            for c in range(4):
                axes[r, c].axis("off")
                if c < len(sub):
                    row = sub.iloc[c]
                    axes[r, c].imshow(Image.open(C.ROOT / row.path), cmap="gray")
                    axes[r, c].set_title(f"{row.cls[:8]} {row.orig_split}", fontsize=7)
        fig.suptitle("Four slices from each of four similarity groups (= one MRI volume)"); fig.tight_layout()
        fig.savefig(C.FIGURES / "near_duplicates_examples.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
