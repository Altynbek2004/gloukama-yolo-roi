"""Aggregate evaluation results of several runs into thesis tables.

Run:  .venv/bin/python -m src.models.aggregate
Output: outputs/tables/phase3_summary.csv (+ printed markdown)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config

GROUPS = {
    "EfficientNet-B0 @384 (3 seeds)": ["efficientnet_b0_s384_seed42",
                                       "efficientnet_b0_s384_seed1",
                                       "efficientnet_b0_s384_seed2"],
    "ResNet50 @384 (1 seed)": ["resnet50_s384_seed42"],
    "EfficientNet-B0 @224 (1 seed)": ["efficientnet_b0_s224_seed42"],
    "EfficientNet-B0 @384 + Graham (1 seed)": ["efficientnet_b0_s384_seed42_graham"],
}
COLS = ["val (internal)", "REFUGE1", "ORIGA", "PAPILA", "DRISHTI", "G1020"]


def run_aucs(run: str) -> dict:
    d = config.OUTPUT_DIR / "runs" / run
    ev = pd.read_csv(d / "eval.csv").set_index("dataset")["auc"].to_dict()
    p = pd.read_csv(d / "preds.csv")
    ex = p[(p["split"] == "external") & (p["source"] != "G1020")]
    ev["external excl. G1020"] = roc_auc_score(ex["label"], ex["prob"])
    return ev


def main():
    rows = []
    for name, runs in GROUPS.items():
        res = pd.DataFrame([run_aucs(r) for r in runs])
        row = {"model": name}
        for c in COLS + ["external excl. G1020"]:
            m, s = res[c].mean(), res[c].std(ddof=1) if len(res) > 1 else np.nan
            row[c] = f"{m:.3f}" + (f" ± {s:.3f}" if len(res) > 1 else "")
        rows.append(row)
    out = pd.DataFrame(rows)
    (config.OUTPUT_DIR / "tables").mkdir(exist_ok=True)
    out.to_csv(config.OUTPUT_DIR / "tables" / "phase3_summary.csv", index=False)
    print(out.to_markdown(index=False))


if __name__ == "__main__":
    main()
