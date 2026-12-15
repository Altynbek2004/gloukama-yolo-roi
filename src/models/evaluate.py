"""Phase 3: evaluate a trained checkpoint on val and every external source.

The decision threshold is fixed on the validation set (Youden) and applied
unchanged to external data, so the sensitivity/specificity drop reflects
real domain shift.

Run:  .venv/bin/python -m src.models.evaluate --run efficientnet_b0_s224_seed42
Output: outputs/runs/<run>/eval.csv, preds.csv
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from src.data.dataset import FundusDataset
from src.models.build import build_model
from src.models.train import predict
from src.utils.metrics import bootstrap_auc_ci, compute_metrics


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi if hi == 1 else p < hi)
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


@torch.no_grad()
def predict_tta(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        x_dev = x.to(device)
        p1 = torch.sigmoid(model(x_dev).squeeze(1))
        p2 = torch.sigmoid(model(torch.flip(x_dev, dims=[-1])).squeeze(1))
        ps.append((0.5 * (p1 + p2)).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()

    run_dir = config.OUTPUT_DIR / "runs" / a.run
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    device = config.get_device()
    model = build_model(ck["model"], pretrained=False)
    model.load_state_dict(ck["state"])
    model.to(device)
    thr, size = ck["thr"], ck["size"]
    splits_csv = a.splits or ck.get("splits")
    tag = a.tag if a.tag is not None else ck.get("tag", "")
    print(f"{a.run}: threshold from val = {thr:.3f} | tta={a.tta}")

    ds = FundusDataset(["val", "external"], size, train=False, prep=ck.get("prep", "plain"),
                       splits_csv=splits_csv, tag=tag)
    loader = DataLoader(ds, 64, num_workers=a.workers)
    y, p = predict_tta(model, loader, device) if a.tta else predict(model, loader, device)
    df = ds.df[["name", "source", "split", "label"]].copy()
    df["prob"] = p
    preds_name = "preds_tta.csv" if a.tta else "preds.csv"
    eval_name = "eval_tta.csv" if a.tta else "eval.csv"
    df.to_csv(run_dir / preds_name, index=False)

    rows = []
    groups = [("val (internal)", df["split"] == "val"),
              ("external (all)", df["split"] == "external")]
    groups += [(s, df["source"] == s) for s in config.EXTERNAL_SOURCES]
    for name, mask in groups:
        d = df[mask]
        m = compute_metrics(d["label"], d["prob"], thr)
        lo, hi = bootstrap_auc_ci(d["label"].values, d["prob"].values)
        rows.append({"dataset": name, "n": m["n"], "glaucoma": int(d["label"].sum()),
                     "auc": m["auc"], "auc_lo": lo, "auc_hi": hi,
                     "sens": m["sensitivity"], "spec": m["specificity"],
                     "f1": m["f1"], "ece": ece(d["label"], d["prob"])})
    res = pd.DataFrame(rows)
    res.to_csv(run_dir / eval_name, index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
