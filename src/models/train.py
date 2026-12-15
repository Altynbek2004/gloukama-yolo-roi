"""Phase 2: train a glaucoma classifier.

Run:  .venv/bin/python -m src.models.train --model efficientnet_b0 --seed 42
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from src.data.dataset import FundusDataset
from src.models.build import build_model
from src.utils.metrics import compute_metrics, youden_threshold


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device)).squeeze(1)).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--prep", default="plain", choices=["plain", "graham"])
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    set_seed(a.seed)
    device = config.get_device()
    run = (f"{a.model}_s{a.size}_seed{a.seed}"
           + ("" if a.prep == "plain" else f"_{a.prep}")
           + ("" if not a.tag else f"_{a.tag}"))
    out_dir = config.OUTPUT_DIR / "runs" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    print("device:", device, "| run:", run)

    tr = FundusDataset("train", a.size, train=True, prep=a.prep, splits_csv=a.splits, tag=a.tag)
    va = FundusDataset("val", a.size, train=False, prep=a.prep, splits_csv=a.splits, tag=a.tag)
    tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0, drop_last=True)
    vl = DataLoader(va, a.batch * 2, num_workers=a.workers,
                    persistent_workers=a.workers > 0)

    model = build_model(a.model).to(device)
    pos_weight = torch.tensor((tr.labels == 0).sum() / (tr.labels == 1).sum(),
                              dtype=torch.float32).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best_auc, bad, history = -1, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tqdm(tl, desc=f"ep{ep}", mininterval=30):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x).squeeze(1), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        yv, pv = predict(model, vl, device)
        m = compute_metrics(yv, pv, youden_threshold(yv, pv))
        rec = {"epoch": ep, "train_loss": tot / len(tl), **m, "time": time.time() - t0}
        history.append(rec)
        print(f"ep{ep} loss {rec['train_loss']:.4f} val_auc {m['auc']:.4f} "
              f"sens {m['sensitivity']:.3f} spec {m['specificity']:.3f} ({rec['time']:.0f}s)")
        if m["auc"] > best_auc:
            best_auc, bad = m["auc"], 0
            torch.save({"model": a.model, "state": model.state_dict(),
                        "thr": m["thr"], "size": a.size, "prep": a.prep, "val_auc": best_auc,
                        "splits": a.splits or str(config.SPLITS_CSV), "tag": a.tag},
                       out_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    print("best val AUC:", best_auc)


if __name__ == "__main__":
    main()
