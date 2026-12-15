"""Summarise XAI evaluation: per-method tables, paired Wilcoxon tests vs. random
control and between methods.

Run:  .venv/bin/python -m src.xai.analyze --run efficientnet_b0_s384_seed42
Output: outputs/tables/xai_summary_<run>.csv, xai_per_source_<run>.csv, xai_tests_<run>.csv
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config

METRICS = ["enrichment", "pointing", "iou_topk", "del_auc", "ins_auc"]
HIGHER_BETTER = {"enrichment": True, "pointing": True, "iou_topk": True,
                 "del_auc": False, "ins_auc": True}


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="efficientnet_b0_s384_seed42")
    a = ap.parse_args()
    t = config.OUTPUT_DIR / "tables"
    df = pd.read_csv(t / f"xai_eval_{a.run}.csv")
    print(f"{a.run}: {df.name.nunique()} images, {df.method.nunique()} methods")

    rows = []
    for m, g in df.groupby("method"):
        row = {"method": m, "n": len(g)}
        for k in METRICS:
            lo, hi = boot_ci(g[k])
            row[k] = f"{g[k].mean():.3f} [{lo:.3f},{hi:.3f}]"
        gp = g[g.pred_pos]
        row["n_pred_pos"] = len(gp)
        row["del_auc (pred+)"] = round(gp.del_auc.mean(), 3) if len(gp) else np.nan
        row["ins_auc (pred+)"] = round(gp.ins_auc.mean(), 3) if len(gp) else np.nan
        for k in ("del_auc", "ins_auc"):
            if len(gp):
                lo, hi = boot_ci(gp[k])
                row[f"{k} (pred+) CI"] = f"{gp[k].mean():.3f} [{lo:.3f},{hi:.3f}]"
        rows.append(row)
    summ = pd.DataFrame(rows).set_index("method")
    order = ["lime", "shap", "gradcampp_l2", "gradcam_l2", "gradcampp", "gradcam", "random"]
    summ = summ.loc[[o for o in order if o in summ.index]]
    summ.to_csv(t / f"xai_summary_{a.run}.csv")
    print(summ.to_markdown())

    per_src = df.pivot_table(index="method", columns="source", values="enrichment").round(2)
    per_src.to_csv(t / f"xai_per_source_{a.run}.csv")
    print("\nEnrichment per source\n", per_src.to_markdown())

    wide = {k: df.pivot_table(index="name", columns="method", values=k) for k in METRICS}
    # Faithfulness of an explanation for the *glaucoma* logit is only well defined when
    # the model actually predicts glaucoma, so deletion/insertion are also tested on the
    # predicted-positive subset ("_pos").
    pos = df[df.pred_pos]
    for k in ("del_auc", "ins_auc"):
        wide[f"{k}_pos"] = pos.pivot_table(index="name", columns="method", values=k)
    tests = []
    methods = [m for m in order if m in df.method.unique() and m != "random"]
    for k in wide:
        for m in methods:                                # each method vs random control
            x, y = wide[k][m], wide[k]["random"]
            p = wilcoxon(x, y).pvalue
            tests.append({"metric": k, "A": m, "B": "random", "mean_diff": (x - y).mean(), "p": p})
        for m1, m2 in itertools.combinations(methods, 2):   # all methods pairwise
            x, y = wide[k][m1], wide[k][m2]
            tests.append({"metric": k, "A": m1, "B": m2, "mean_diff": (x - y).mean(),
                          "p": wilcoxon(x, y).pvalue})
    tt = pd.DataFrame(tests)
    tt["p_holm"] = np.nan
    for k, idx in tt.groupby("metric").groups.items():       # Holm correction per metric
        p = tt.loc[idx, "p"].values
        o = np.argsort(p)
        adj = np.empty_like(p)
        run_max = 0.0
        for rank, j in enumerate(o):
            run_max = max(run_max, (len(p) - rank) * p[j])
            adj[j] = min(1.0, run_max)
        tt.loc[idx, "p_holm"] = adj
    tt.to_csv(t / f"xai_tests_{a.run}.csv", index=False)
    print("\nPaired Wilcoxon (Holm-adjusted):")
    print(tt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
