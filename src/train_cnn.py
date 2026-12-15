"""Step 5c: ResNet-18 transfer learning (ImageNet weights, full fine-tuning).

- 224x224 input, grey -> 3 channels, ImageNet normalisation (fixed constants: nothing fitted on data)
- training-only augmentation (see cnn_common.TRAIN_TF)
- class-weighted cross-entropy (weights from TRAIN counts only) for imbalance
- AdamW, lower LR for the pretrained backbone than for the new head, cosine schedule
- model selection / early stopping on VALIDATION macro-F1; test set is predicted once, at the end

Usage: python train_cnn.py --scheme split_subject|split_image [--epochs N]
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

import config as C
from cnn_common import EVAL_TF, TRAIN_TF, MRIDataset, build_resnet18
from common import load_split, save_predictions, save_run_info, set_seed

NAME = "resnet18_finetune"


@torch.no_grad()
def predict(model, dl):
    model.eval()
    return np.concatenate([torch.softmax(model(x), 1).numpy() for x, _ in dl])


def main(scheme, epochs):
    set_seed()
    torch.set_num_threads(4)
    g = torch.Generator().manual_seed(C.SEED)
    df = load_split(scheme)
    parts = {p: df[df.split == p].reset_index(drop=True) for p in ("train", "val", "test")}
    dl_tr = DataLoader(MRIDataset(parts["train"], TRAIN_TF), batch_size=C.BATCH_SIZE, shuffle=True,
                       generator=g, num_workers=C.NUM_WORKERS, persistent_workers=True)
    dl_va = DataLoader(MRIDataset(parts["val"], EVAL_TF), batch_size=64, num_workers=C.NUM_WORKERS)
    dl_te = DataLoader(MRIDataset(parts["test"], EVAL_TF), batch_size=64, num_workers=C.NUM_WORKERS)

    counts = np.bincount(parts["train"].y, minlength=3)
    w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32)
    model = build_resnet18()
    head = list(model.fc.parameters())
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": C.LR_BACKBONE},
                             {"params": head, "lr": C.LR_HEAD}], weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    best, best_ep, history, bad = -1, -1, [], 0
    ckpt = C.MODELS / f"{NAME}__{scheme}.pt"
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0
        for x, y in dl_tr:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        pv = predict(model, dl_va)
        f1 = f1_score(parts["val"].y, pv.argmax(1), average="macro")
        acc = (pv.argmax(1) == parts["val"].y.values).mean()
        history.append(dict(epoch=ep, train_loss=tot / len(parts["train"]), val_macro_f1=f1, val_acc=acc,
                            sec=time.time() - t0))
        print(json.dumps(history[-1]), flush=True)
        if f1 > best:
            best, best_ep, bad = f1, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= C.EARLY_STOP_PATIENCE:
                print("early stop"); break
    train_time = time.time() - t_start

    model.load_state_dict(torch.load(ckpt))
    save_predictions(parts["val"], predict(model, dl_va), NAME, scheme, "val")
    t0 = time.time(); pt = predict(model, dl_te); inf = time.time() - t0
    save_predictions(parts["test"], pt, NAME, scheme, "test")
    save_run_info(NAME, scheme, dict(
        best_epoch=best_ep, best_val_macro_f1=best, history=history, train_time_s=train_time,
        inference_ms_per_image=1000 * inf / len(pt), model_size_mb=ckpt.stat().st_size / 1e6,
        hyperparameters=dict(epochs_max=epochs, batch=C.BATCH_SIZE, lr_head=C.LR_HEAD,
                             lr_backbone=C.LR_BACKBONE, weight_decay=C.WEIGHT_DECAY,
                             patience=C.EARLY_STOP_PATIENCE, input=C.CNN_INPUT,
                             class_weights=w.tolist(), augmentation=str(TRAIN_TF))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="split_subject", choices=C.SPLIT_SCHEMES)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    a = ap.parse_args()
    main(a.scheme, a.epochs)
