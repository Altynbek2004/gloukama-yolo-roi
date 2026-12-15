"""Step 3: quantitative XAI localisation vs. ground-truth optic disc / cup masks.

The ground-truth masks only exist for the external datasets, which is exactly
where we study the domain shift. Masks are pushed through the SAME geometry as
the cached images (black-border crop -> square pad -> resize).

Metrics per (image, method):
  energy_disc   share of heatmap mass inside the optic disc (OD)
  enrichment    energy_disc / OD area fraction  (1.0 == uniform/random heatmap)
  pointing      1 if the heatmap maximum falls inside the dilated OD
  iou_topk      IoU between OD and the top-|OD| heatmap pixels
  energy_cup    share of heatmap mass inside the optic cup (OC)

Run:  .venv/bin/python -m src.xai.metrics --run efficientnet_b0_s384_seed42 --n 30
Output: outputs/tables/xai_loc_<run>.csv  (per image)  and ..._summary.csv
"""
import argparse

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from src.data.cache import cache_path
from src.xai.explain import METHODS, explain, load_run

SRC_DIRS = {"od": "optic-disc", "oc": "optic-cup"}


def _geometry(fundus_path: str):
    """Reproduce the crop box used by src.data.cache.preprocess."""
    img = cv2.imread(fundus_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 15)
    box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else \
        (0, img.shape[0], 0, img.shape[1])
    return box, img.shape[:2]


def load_mask(name: str, kind: str, fundus_path: str, size: int):
    box, (H, W) = _geometry(fundus_path)
    p = config.DATA_DIR / SRC_DIRS[kind] / SRC_DIRS[kind] / f"{name}.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    y0, y1, x0, x1 = box
    m = m[y0:y1, x0:x1]
    h, w = m.shape
    s = max(h, w)
    canvas = np.zeros((s, s), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = m
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_NEAREST)
    return canvas > 127


def localisation_metrics(heat: np.ndarray, od: np.ndarray, oc) -> dict:
    heat = heat.astype(np.float64)
    total = heat.sum() + 1e-12
    area = od.mean()
    energy = heat[od].sum() / total
    k = int(od.sum())
    top = np.zeros_like(od)
    top.ravel()[np.argsort(heat.ravel())[-k:]] = True
    iou = (top & od).sum() / max((top | od).sum(), 1)
    r = max(3, int(0.03 * od.shape[0]))
    dil = cv2.dilate(od.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    y, x = np.unravel_index(np.argmax(heat), heat.shape)
    return {
        "energy_disc": energy,
        "enrichment": energy / area,
        "pointing": float(dil[y, x]),
        "iou_topk": iou,
        "energy_cup": (heat[oc].sum() / total) if oc is not None and oc.any() else np.nan,
        "disc_area": area,
        "pointing_chance": dil.mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="efficientnet_b0_s384_seed42")
    ap.add_argument("--n", type=int, default=30, help="images per source (half per class)")
    ap.add_argument("--sources", nargs="+", default=["REFUGE1", "ORIGA", "PAPILA", "DRISHTI"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()

    model, ck = load_run(a.run)
    arch, size = ck["model"], ck["size"]
    arr = np.load(cache_path(size, ck.get("prep", "plain")), mmap_mode="r")
    df = pd.read_csv(config.SPLITS_CSV)
    df["row"] = np.arange(len(df))
    preds = pd.read_csv(config.OUTPUT_DIR / "runs" / a.run / "preds.csv")[["name", "prob"]]
    df = df.merge(preds, on="name", how="left")
    rng = np.random.default_rng(0)
    bg = [np.array(arr[i]) for i in rng.choice(df.index[df.split == "train"], 12, replace=False)]

    rows = []
    for src in a.sources:
        d = df[(df.source == src) & (df.split == "external")]
        pick = pd.concat([g.sample(min(a.n // 2, len(g)), random_state=0)
                          for _, g in d.groupby("label")])
        for _, r in tqdm(pick.iterrows(), total=len(pick), desc=src, mininterval=30):
            od = load_mask(r["name"], "od", r["path"], size)
            oc = load_mask(r["name"], "oc", r["path"], size)
            if od is None or od.sum() < 10:
                continue
            img = np.array(arr[int(r["row"])])
            for m in a.methods:
                h = explain(model, arch, img, m, background=bg)
                rows.append({"name": r["name"], "source": src, "label": int(r["label"]),
                             "prob": r["prob"], "method": m,
                             **localisation_metrics(h, od, oc)})
        out = config.OUTPUT_DIR / "tables"
        out.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(out / f"xai_loc_{a.run}.csv", index=False)

    res = pd.DataFrame(rows)
    summ = res.groupby(["method", "source"])[
        ["enrichment", "energy_disc", "pointing", "pointing_chance", "iou_topk", "energy_cup"]
    ].mean().round(3)
    summ.to_csv(config.OUTPUT_DIR / "tables" / f"xai_loc_{a.run}_summary.csv")
    print(summ.to_string())
    print("\nOVERALL by method")
    print(res.groupby("method")[["enrichment", "pointing", "pointing_chance", "iou_topk"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
