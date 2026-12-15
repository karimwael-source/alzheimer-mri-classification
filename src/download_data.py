"""Step 1: download the dataset (pinned revision) and decode it to PNG files.

Output: data/images/<class>/<origsplit>_<index>.png and data/raw/manifest.csv
The provider's own train/test split is NOT reused: it is recorded in the manifest
only, because we rebuild leakage-aware splits ourselves (see make_splits.py).
"""
import io
import json
from datetime import date

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

import config as C


def main():
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, fname in C.HF_FILES.items():
        path = hf_hub_download(C.HF_REPO, fname, repo_type="dataset",
                               revision=C.HF_REVISION, local_dir=C.DATA_RAW)
        df = pd.read_parquet(path)
        for i, r in df.iterrows():
            label = int(r["label"])
            cls = C.CLASS_NAMES[label]
            out_dir = C.DATA_IMAGES / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            raw = r["image"]["bytes"]
            img = Image.open(io.BytesIO(raw))
            fmt, mode, size = img.format, img.mode, img.size
            out = out_dir / f"{split}_{i:05d}.png"
            img.save(out)
            rows.append(dict(path=str(out.relative_to(C.ROOT)), label=label, cls=cls,
                             orig_split=split, orig_format=fmt, mode=mode,
                             width=size[0], height=size[1]))
    man = pd.DataFrame(rows)
    man.to_csv(C.DATA_RAW / "manifest.csv", index=False)
    meta = dict(source=f"https://huggingface.co/datasets/{C.HF_REPO}",
                revision=C.HF_REVISION, license="apache-2.0 (as declared on dataset card)",
                access_date=str(date.today()), n_images=len(man))
    (C.DATA_RAW / "provenance.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(man.groupby(["orig_split", "cls"]).size())


if __name__ == "__main__":
    main()
