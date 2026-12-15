"""Phase 5 evaluation: localisation + faithfulness of XAI heatmaps.

Per (image, method) it computes
  * localisation vs optic disc/cup masks (see src.xai.metrics)
  * deletion AUC  (lower = better): remove most-important pixels first
  * insertion AUC (higher = better): add most-important pixels first to a blurred image
A smoothed-noise heatmap ("random") is the control for both.

Run:  .venv/bin/python -m src.xai.evaluate_xai --run efficientnet_b0_s384_seed42 --n 60
Output: outputs/tables/xai_eval_<run>.csv (per image & method, resumable per source)
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import config
from src.data.cache import cache_path
from src.xai.explain import explain, load_run, to_tensor
from src.xai.metrics import load_mask, localisation_metrics

# name -> (explain method, cam layer index). "_l2" = higher-resolution layer (24x24).
METHODS = {
    "gradcam": ("gradcam", -1), "gradcam_l2": ("gradcam", -2),
    "gradcampp": ("gradcampp", -1), "gradcampp_l2": ("gradcampp", -2),
    "lime": ("lime", -1), "shap": ("shap", -1),
}


@torch.no_grad()
def _probs(model, imgs, device, bs=22):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.cat([to_tensor(im, device) for im in imgs[i:i + bs]])
        out.append(torch.sigmoid(model(x).squeeze(1)).cpu())
    return torch.cat(out).numpy()


def faithfulness(model, img, heat, device, steps=20, rng=None):
    """Deletion / insertion AUC with a blurred-image baseline."""
    h, w = heat.shape
    base = cv2.GaussianBlur(img, (0, 0), sigmaX=h / 20)
    noise = (rng.random(heat.shape) * 1e-6).astype(np.float32)
    order = np.argsort(-(heat + noise).ravel())            # most important first
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    rank = rank.reshape(h, w)
    fr = np.linspace(0, 1, steps + 1)
    dele, ins = [], []
    for f in fr:
        keep_top = rank < int(f * h * w)                    # top-f most important pixels
        dele.append(np.where(keep_top[..., None], base, img))
        ins.append(np.where(keep_top[..., None], img, base))
    pd_, pi_ = _probs(model, dele, device), _probs(model, ins, device)
    return float(np.trapezoid(pd_, fr)), float(np.trapezoid(pi_, fr))


def random_heat(shape, rng):
    n = rng.random(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), shape[0] / 25)
    return (n - n.min()) / (n.max() - n.min() + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="efficientnet_b0_s384_seed42")
    ap.add_argument("--n", type=int, default=60, help="images per source (half per class)")
    ap.add_argument("--sources", nargs="+", default=["REFUGE1", "ORIGA", "PAPILA", "DRISHTI"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    a = ap.parse_args()

    device = config.get_device()
    model, ck = load_run(a.run, device)
    arch, size, thr = ck["model"], ck["size"], ck["thr"]
    arr = np.load(cache_path(size, ck.get("prep", "plain")), mmap_mode="r")
    df = pd.read_csv(config.SPLITS_CSV)
    df["row"] = np.arange(len(df))
    preds = pd.read_csv(config.OUTPUT_DIR / "runs" / a.run / "preds.csv")[["name", "prob"]]
    df = df.merge(preds, on="name", how="left")
    rng = np.random.default_rng(0)
    bg = [np.array(arr[i]) for i in rng.choice(df.index[df.split == "train"], 12, replace=False)]

    out_csv = config.OUTPUT_DIR / "tables" / f"xai_eval_{a.run}.csv"
    out_csv.parent.mkdir(exist_ok=True)
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {r["source"] for r in rows}

    for src in a.sources:
        if src in done:
            print("skip", src, flush=True)
            continue
        d = df[(df.source == src) & (df.split == "external")]
        pick = pd.concat([g.sample(min(a.n // 2, len(g)), random_state=0)
                          for _, g in d.groupby("label")])
        for _, r in tqdm(pick.iterrows(), total=len(pick), desc=src, mininterval=60):
            od = load_mask(r["name"], "od", r["path"], size)
            oc = load_mask(r["name"], "oc", r["path"], size)
            if od is None or od.sum() < 10:
                continue
            img = np.array(arr[int(r["row"])])
            heats = {m: explain(model, arch, img, METHODS[m][0], background=bg,
                                cam_layer=METHODS[m][1]) for m in a.methods}
            heats["random"] = random_heat(img.shape[:2], rng)
            for m, h in heats.items():
                da, ia = faithfulness(model, img, h, device, rng=rng)
                rows.append({"name": r["name"], "source": src, "label": int(r["label"]),
                             "prob": r["prob"], "pred_pos": bool(r["prob"] >= thr),
                             "method": m, "del_auc": da, "ins_auc": ia,
                             **localisation_metrics(h, od, oc)})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print("saved", src, len(rows), flush=True)
    print("DONE", out_csv)


if __name__ == "__main__":
    main()
