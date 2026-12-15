"""Step 4b: Grand Ensemble (TTA + Multi-Scale + Vision Transformer + U-Net 5 Biomarkers)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import config
from src.models.evaluate import ece
from src.utils.metrics import bootstrap_auc_ci, compute_metrics, youden_threshold


def logit_arr(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def sigmoid_arr(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def calibrate_prob(p: np.ndarray, thr: float) -> np.ndarray:
    thr_c = min(max(float(thr), 1e-4), 1.0 - 1e-4)
    thr_logit = math.log(thr_c / (1.0 - thr_c))
    return sigmoid_arr(logit_arr(p) - thr_logit)


def fit_meta_learner(
    X_raw: np.ndarray, y: np.ndarray, val_mask: np.ndarray, n_splits: int = 5, seed: int = 42
) -> tuple[np.ndarray, LogisticRegression]:
    """Stacking meta-learner trained on the internal validation split only.

    * val rows receive OUT-OF-FOLD predictions (stratified K-fold), so reported
      val AUC / ECE are not in-sample (no optimistic bias);
    * external rows are scored by a model refit on the whole val split
      (external data are never used for fitting).
    """
    val_idx = np.where(val_mask)[0]
    y_val = y[val_idx]
    probs = np.zeros(len(X_raw), dtype=np.float64)

    def _make() -> tuple[StandardScaler, LogisticRegression]:
        return StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=seed)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(val_idx, y_val):
        sc, clf = _make()
        clf.fit(sc.fit_transform(X_raw[val_idx[tr]]), y_val[tr])
        probs[val_idx[te]] = clf.predict_proba(sc.transform(X_raw[val_idx[te]]))[:, 1]

    sc, clf = _make()
    clf.fit(sc.fit_transform(X_raw[val_idx]), y_val)
    non_val = ~val_mask
    probs[non_val] = clf.predict_proba(sc.transform(X_raw[non_val]))[:, 1]
    return probs, clf


def paired_bootstrap_delta_auc(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n: int = 2000, seed: int = 0
) -> tuple[float, float, float, float]:
    """ΔAUC = AUC(a) - AUC(b) with paired bootstrap 95% CI and two-sided bootstrap p-value."""
    from sklearn.metrics import roc_auc_score

    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(seed)
    delta = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b))
    ds = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        ds.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    ds = np.asarray(ds)
    p_two = float(min(1.0, 2.0 * min((ds <= 0).mean(), (ds >= 0).mean())))
    return delta, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), p_two


def load_preds(run_name: str, tta: bool = False) -> tuple[pd.DataFrame, float]:
    run_dir = config.OUTPUT_DIR / "runs" / run_name
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    fname = "preds_tta.csv" if tta and (run_dir / "preds_tta.csv").exists() else "preds.csv"
    df = pd.read_csv(run_dir / fname)
    return df, float(ck["thr"])


def evaluate_groups(df: pd.DataFrame, prob_col: str, thr: float, label: str) -> list[dict]:
    rows = []
    no_g1020 = ["REFUGE1", "DRISHTI", "ORIGA", "PAPILA"]
    # PAPILA images were used to train the YOLOv8s OD/OC detector and the U-Net
    # segmenter (localisation only, no diagnostic labels), so a PAPILA-free pooled
    # external group is reported as a contamination sensitivity analysis.
    clean_ext = ["REFUGE1", "DRISHTI", "ORIGA"]
    groups = [
        ("val (internal)", df["split"] == "val"),
        ("external (all)", df["split"] == "external"),
        ("external (w/o G1020)", df["source"].isin(no_g1020)),
        ("external (w/o G1020, PAPILA)", df["source"].isin(clean_ext)),
    ] + [(s, df["source"] == s) for s in config.EXTERNAL_SOURCES]

    ext_aucs = []
    for gname, mask in groups:
        d = df[mask]
        m = compute_metrics(d["label"].values, d[prob_col].values, thr)
        lo, hi = bootstrap_auc_ci(d["label"].values, d[prob_col].values, n=1000, seed=0)
        e = ece(d["label"].values, d[prob_col].values)
        if gname in no_g1020:
            ext_aucs.append(m["auc"])
        rows.append(
            {
                "model": label,
                "dataset": gname,
                "n": m["n"],
                "glaucoma": int(d["label"].sum()),
                "auc": round(m["auc"], 4),
                "auc_lo": round(lo, 4),
                "auc_hi": round(hi, 4),
                "sens": round(m["sensitivity"], 4),
                "spec": round(m["specificity"], 4),
                "f1": round(m["f1"], 4),
                "ece": round(e, 4),
            }
        )
    rows.append(
        {
            "model": label,
            "dataset": "macro_mean (w/o G1020)",
            "n": int(df[df["source"].isin(no_g1020)].shape[0]),
            "glaucoma": int(df.loc[df["source"].isin(no_g1020), "label"].sum()),
            "auc": round(float(np.mean(ext_aucs)), 4),
            "auc_lo": np.nan,
            "auc_hi": np.nan,
            "sens": np.nan,
            "spec": np.nan,
            "f1": np.nan,
            "ece": np.nan,
        }
    )
    return rows


def plot_grand_chart(res_df: pd.DataFrame, out_path: Path) -> None:
    datasets = ["val (internal)", "REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "external (w/o G1020)", "G1020"]
    labels = ["Val (int)", "REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "Ext Pooled\n(w/o G1020)", "G1020"]
    models = res_df["model"].drop_duplicates().tolist()
    palette = ["#7f8c8d", "#4a90d9", "#2ca02c", "#9467bd", "#17becf", "#ff7f0e", "#d62728", "#8c564b"]

    fig, ax = plt.subplots(figsize=(14.5, 5.8), dpi=150)
    x = np.arange(len(datasets))
    w = min(0.11, 0.84 / max(1, len(models)))

    for i, mname in enumerate(models):
        sub = res_df[res_df["model"] == mname].set_index("dataset")
        vals = [float(sub.loc[d, "auc"]) for d in datasets]
        offset = (i - (len(models) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, w, label=mname, color=palette[i % len(palette)])
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.008,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.35, 1.05)
    ax.set_ylabel("ROC-AUC", fontsize=10)
    ax.set_title("Progression to Grand Ensemble-4 (TTA + ROI-Plus + Vision Transformer + U-Net Biomarkers)", fontsize=11.5, fontweight="bold")
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_base, thr_base = load_preds("resnet50_s384_seed42", tta=False)
    df_full_tta, thr_full = load_preds("resnet50_s384_seed42_eyepacs", tta=True)
    df_roi_r50_tta, thr_roi_r50 = load_preds("resnet50_s224_seed42_roi_eyepacs", tta=True)
    df_roi_cnx_tta, thr_roi_cnx = load_preds("convnext_tiny_s224_seed42_roi_eyepacs", tta=True)

    vit_run = None
    for cand in (
        "swin_tiny_s224_seed42_roi_plus",
        "swin_tiny_s224_seed42_roi_eyepacs",
        "eva02_tiny_s224_seed42_roi_plus",
        "eva02_tiny_s224_seed42_roi_eyepacs",
    ):
        if (config.OUTPUT_DIR / "runs" / cand / "preds_tta.csv").exists() or (config.OUTPUT_DIR / "runs" / cand / "preds.csv").exists():
            vit_run = cand
            break
    if vit_run is None:
        raise FileNotFoundError("No Vision Transformer ROI run found!")
    df_vit_tta, thr_vit = load_preds(vit_run, tta=True)
    df_vit_std, _ = load_preds(vit_run, tta=False)

    assert (df_base["name"] == df_full_tta["name"]).all()
    assert (df_full_tta["name"] == df_roi_r50_tta["name"]).all()
    assert (df_roi_r50_tta["name"] == df_roi_cnx_tta["name"]).all()
    assert (df_roi_cnx_tta["name"] == df_vit_tta["name"]).all()

    df = df_full_tta[["name", "source", "split", "label"]].copy()
    df["p_base"] = calibrate_prob(df_base["prob"].values, thr_base)
    df["p_full_tta"] = calibrate_prob(df_full_tta["prob"].values, thr_full)
    df["p_roi_r50_tta"] = calibrate_prob(df_roi_r50_tta["prob"].values, thr_roi_r50)
    df["p_roi_cnx_tta"] = calibrate_prob(df_roi_cnx_tta["prob"].values, thr_roi_cnx)
    df["p_vit_std"] = calibrate_prob(df_vit_std["prob"].values, thr_vit)
    df["p_vit_tta"] = calibrate_prob(df_vit_tta["prob"].values, thr_vit)

    df["p_ens3_tta"] = (df["p_full_tta"] + df["p_roi_r50_tta"] + df["p_roi_cnx_tta"]) / 3.0
    df["p_ens4_tta"] = (df["p_full_tta"] + df["p_roi_r50_tta"] + df["p_roi_cnx_tta"] + df["p_vit_tta"]) / 4.0

    # Merge U-Net 5 biomarkers
    bm_df = pd.read_csv(config.OUTPUT_DIR / "unet_biomarkers_val_ext.csv")
    bm_cols = ["unet_vcdr", "unet_hcdr", "unet_area_cdr", "unet_inf_rim", "unet_isnt_ratio"]
    merged = df.merge(bm_df[["name"] + bm_cols], on="name", how="left")
    val_mask = merged["split"] == "val"
    for c in bm_cols:
        med = float(merged.loc[val_mask, c].median())
        merged[c] = merged[c].fillna(med)

    X_raw = np.column_stack(
        [
            logit_arr(merged["p_full_tta"].values),
            logit_arr(merged["p_roi_r50_tta"].values),
            logit_arr(merged["p_roi_cnx_tta"].values),
            logit_arr(merged["p_vit_tta"].values),
        ]
        + [merged[c].values for c in bm_cols]
    )
    probs_meta, clf = fit_meta_learner(X_raw, merged["label"].values.astype(int), val_mask.values)
    merged["p_ens4_unet5"] = probs_meta
    # Youden threshold from out-of-fold val predictions, applied unchanged to external data.
    thr_ens4_unet5 = youden_threshold(merged.loc[val_mask, "label"].values, merged.loc[val_mask, "p_ens4_unet5"].values)
    print(f"Grand Ensemble-4 + U-Net 5BM (val 5-fold OOF, refit on full val for external) "
          f"weights={np.round(clf.coef_[0], 3)} thr={thr_ens4_unet5:.3f}")

    all_rows = []
    specs = [
        ("Full ResNet-50 (384, base)", "p_base", 0.50),
        ("Full ResNet-50 (384, TTA)", "p_full_tta", 0.50),
        ("ROI ResNet-50 (224, TTA)", "p_roi_r50_tta", 0.50),
        ("ROI ConvNeXt-Tiny (224, TTA)", "p_roi_cnx_tta", 0.50),
        ("ROI Swin-Tiny (224, TTA)", "p_vit_tta", 0.50),
        ("Ensemble-3 (TTA)", "p_ens3_tta", 0.50),
        ("Grand Ensemble-4 (TTA)", "p_ens4_tta", 0.50),
        ("Grand Ensemble-4 + U-Net 5BM", "p_ens4_unet5", thr_ens4_unet5),
    ]
    for label, col, thr in specs:
        all_rows.extend(evaluate_groups(merged, col, thr, label))

    res_df = pd.DataFrame(all_rows)
    out_csv = config.OUTPUT_DIR / "tables" / "grand_ensemble_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)

    # Paired bootstrap ΔAUC: Grand Ensemble-4 vs. each component on pooled external sets
    delta_rows = []
    for gname, srcs in (("external (w/o G1020)", ["REFUGE1", "DRISHTI", "ORIGA", "PAPILA"]),
                        ("external (w/o G1020, PAPILA)", ["REFUGE1", "DRISHTI", "ORIGA"])):
        ext_mask = merged["source"].isin(srcs).values
        for label, col, _ in specs:
            if col == "p_ens4_tta":
                continue
            d, lo, hi, p = paired_bootstrap_delta_auc(
                merged.loc[ext_mask, "label"].values, merged.loc[ext_mask, "p_ens4_tta"].values, merged.loc[ext_mask, col].values
            )
            delta_rows.append({"comparison": f"Grand Ensemble-4 (TTA) - {label}", "dataset": gname,
                               "delta_auc": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p_boot": round(p, 4)})
    delta_df = pd.DataFrame(delta_rows)
    delta_csv = config.OUTPUT_DIR / "tables" / "grand_ensemble_delta_auc.csv"
    delta_df.to_csv(delta_csv, index=False)
    print("\n=== PAIRED BOOTSTRAP ΔAUC (2000 resamples) ===")
    print(delta_df.to_string(index=False))

    pivot = res_df.pivot(index="model", columns="dataset", values="auc")[
        ["val (internal)", "REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "macro_mean (w/o G1020)", "external (w/o G1020)", "external (w/o G1020, PAPILA)", "external (all)", "G1020"]
    ]
    print("\n=== GRAND ENSEMBLE AUC COMPARISON ===")
    print(pivot.round(4).to_string())

    out_fig = config.OUTPUT_DIR / "figures" / "chart_grand_ensemble_sota.png"
    plot_grand_chart(res_df, out_fig)
    print(f"\nSaved table: {out_csv}")
    print(f"Saved chart: {out_fig}")


if __name__ == "__main__":
    main()
