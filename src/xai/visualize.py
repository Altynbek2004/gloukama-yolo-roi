"""Step 2: side-by-side XAI heatmaps on external datasets.

Run:  .venv/bin/python -m src.xai.visualize --run efficientnet_b0_s384_seed42
Output: outputs/figures/xai_<run>_<source>.png
"""
import argparse

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from src.data.cache import cache_path  # noqa: E402
from src.xai.explain import METHODS, explain, load_run  # noqa: E402

TITLES = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "lime": "LIME", "shap": "SHAP"}


def overlay(img, heat, alpha=0.45):
    cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    return (img * (1 - alpha) + cmap * alpha).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="efficientnet_b0_s384_seed42")
    ap.add_argument("--sources", nargs="+", default=["REFUGE1", "ORIGA", "PAPILA", "DRISHTI"])
    ap.add_argument("--per_class", type=int, default=1)
    a = ap.parse_args()

    model, ck = load_run(a.run)
    arch, size, thr = ck["model"], ck["size"], ck["thr"]
    arr = np.load(cache_path(size, ck.get("prep", "plain")), mmap_mode="r")
    splits = pd.read_csv(config.SPLITS_CSV)
    preds = pd.read_csv(config.OUTPUT_DIR / "runs" / a.run / "preds.csv")
    preds = preds.merge(splits.reset_index()[["name", "index"]], on="name")
    rng = np.random.default_rng(0)
    bg_idx = rng.choice(splits.index[splits.split == "train"], 12, replace=False)
    bg = [np.array(arr[i]) for i in bg_idx]

    out_dir = config.OUTPUT_DIR / "figures"
    out_dir.mkdir(exist_ok=True)
    for src in a.sources:
        p = preds[preds.source == src]
        tp = p[(p.label == 1) & (p.prob >= thr)].sort_values("prob", ascending=False)
        tn = p[(p.label == 0) & (p.prob < thr)].sort_values("prob")
        fn = p[(p.label == 1) & (p.prob < thr)].sort_values("prob")
        # (case type, row) -> confident TP, confident TN, missed glaucoma (FN)
        cases = [("TP", r) for _, r in tp.head(a.per_class).iterrows()] \
              + [("TN", r) for _, r in tn.head(a.per_class).iterrows()] \
              + [("FN", r) for _, r in fn.head(a.per_class).iterrows()]
        fig, axes = plt.subplots(len(cases), 1 + len(METHODS),
                                 figsize=(3.2 * (1 + len(METHODS)), 3.2 * len(cases)))
        axes = np.atleast_2d(axes)
        for r, (kind, row) in enumerate(cases):
            img = np.array(arr[int(row["index"])])
            axes[r, 0].imshow(img)
            axes[r, 0].set_title(f"{src} {kind}\ntrue={int(row.label)} p={row.prob:.2f}", fontsize=9)
            for c, m in enumerate(METHODS, start=1):
                h = explain(model, arch, img, m, background=bg)
                axes[r, c].imshow(overlay(img, h))
                axes[r, c].set_title(TITLES[m], fontsize=9)
            print(src, kind, row["name"], flush=True)
        for ax in axes.ravel():
            ax.axis("off")
        plt.tight_layout()
        f = out_dir / f"xai_{a.run}_{src}.png"
        plt.savefig(f, dpi=110)
        plt.close(fig)
        print("saved", f, flush=True)


if __name__ == "__main__":
    main()
