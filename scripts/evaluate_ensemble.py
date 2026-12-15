"""Step 2: Multi-Scale + Multi-Architecture + YOLOv8s vCDR Ensemble evaluation.

Compares:
- Full-Fundus baseline (no EyePACS): resnet50_s384_seed42
- Full-Fundus + EyePACS: resnet50_s384_seed42_eyepacs
- ROI-Crop ResNet-50: resnet50_s224_seed42_roi_eyepacs
- ROI-Crop 2nd model (convnext_tiny or efficientnet_b0)
- Ensemble_2 (Full ResNet50 + ROI ResNet50)
- Ensemble_3 (Full ResNet50 + ROI ResNet50 + ROI 2nd model)
- Ensemble_3 + YOLOv8s vCDR (val-fitted logistic regression, zero external leakage)

Saves:
- outputs/yolo_vcdr_val_ext.csv
- outputs/tables/multiscale_ensemble_comparison.csv
- outputs/figures/chart_multiscale_roi_comparison.png
"""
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
from tqdm import tqdm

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


def load_run_preds(run_name: str) -> tuple[pd.DataFrame, float]:
    run_dir = config.OUTPUT_DIR / "runs" / run_name
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    df = pd.read_csv(run_dir / "preds.csv")
    return df, float(ck["thr"])


def compute_yolo_vcdr(splits_csv: Path, out_csv: Path, weights_path: Path, batch_size: int = 32) -> pd.DataFrame:
    if out_csv.exists():
        cached = pd.read_csv(out_csv)
        if len(cached) >= 4100:
            print(f"Using cached YOLOv8s vCDR predictions: {out_csv} ({len(cached)} rows)")
            return cached

    from ultralytics import YOLO

    sp = pd.read_csv(splits_csv)
    sub = sp[sp["split"].isin(["val", "external"])].copy().reset_index(drop=True)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(weights_path))
    rows = []

    for start in tqdm(range(0, len(sub), batch_size), desc="YOLOv8s vCDR", mininterval=15):
        batch = sub.iloc[start : start + batch_size]
        paths = [str(p) for p in batch["path"]]
        results = model.predict(paths, imgsz=640, conf=0.15, device=device, verbose=False)
        for (_, r), res in zip(batch.iterrows(), results):
            disc_h = np.nan
            cup_h = np.nan
            vcdr = np.nan
            if res.boxes is not None and len(res.boxes) > 0:
                cls = res.boxes.cls.detach().cpu().numpy()
                boxes = res.boxes.xyxy.detach().cpu().numpy()
                confs = res.boxes.conf.detach().cpu().numpy()
                dm = cls == 0
                cm = cls == 1
                if dm.any():
                    db = boxes[dm][int(np.argmax(confs[dm]))]
                    disc_h = float(max(1.0, db[3] - db[1]))
                if cm.any():
                    cb = boxes[cm][int(np.argmax(confs[cm]))]
                    cup_h = float(max(1.0, cb[3] - cb[1]))
                if np.isfinite(disc_h) and np.isfinite(cup_h):
                    vcdr = min(1.0, cup_h / disc_h)
            rows.append(
                {
                    "name": r["name"],
                    "source": r["source"],
                    "split": r["split"],
                    "disc_h": disc_h,
                    "cup_h": cup_h,
                    "yolo_vcdr": vcdr,
                }
            )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"Saved YOLOv8s vCDR predictions: {out_csv} ({out_df['yolo_vcdr'].notna().sum()}/{len(out_df)} valid vCDR)")
    return out_df


def evaluate_model_groups(df: pd.DataFrame, prob_col: str, thr: float, model_label: str) -> list[dict]:
    rows = []
    no_g1020 = ["REFUGE1", "DRISHTI", "ORIGA", "PAPILA"]
    groups = [
        ("val (internal)", df["split"] == "val"),
        ("external (all)", df["split"] == "external"),
        ("external (w/o G1020)", df["source"].isin(no_g1020)),
    ]
    groups += [(s, df["source"] == s) for s in config.EXTERNAL_SOURCES]

    ext_aucs_no_g1020 = []
    for gname, mask in groups:
        d = df[mask]
        m = compute_metrics(d["label"].values, d[prob_col].values, thr)
        lo, hi = bootstrap_auc_ci(d["label"].values, d[prob_col].values, n=1000, seed=0)
        e = ece(d["label"].values, d[prob_col].values)
        if gname in no_g1020:
            ext_aucs_no_g1020.append(m["auc"])
        rows.append(
            {
                "model": model_label,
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
            "model": model_label,
            "dataset": "macro_mean (w/o G1020)",
            "n": int(df[df["source"].isin(no_g1020)].shape[0]),
            "glaucoma": int(df.loc[df["source"].isin(no_g1020), "label"].sum()),
            "auc": round(float(np.mean(ext_aucs_no_g1020)), 4),
            "auc_lo": np.nan,
            "auc_hi": np.nan,
            "sens": np.nan,
            "spec": np.nan,
            "f1": np.nan,
            "ece": np.nan,
        }
    )
    return rows


def plot_comparison(res_df: pd.DataFrame, out_path: Path) -> None:
    datasets = ["val (internal)", "REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "macro_mean (w/o G1020)", "G1020"]
    ds_labels = ["Val (int)", "REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "Mean\n(w/o G1020)", "G1020"]
    models_order = res_df["model"].drop_duplicates().tolist()
    # Keep up to 6 cleanest rows for readable bar chart
    palette = ["#7f8c8d", "#4a90d9", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728", "#17becf"]

    fig, ax = plt.subplots(figsize=(13.5, 5.5), dpi=150)
    x = np.arange(len(datasets))
    n_m = len(models_order)
    w = min(0.13, 0.82 / max(1, n_m))

    for i, mname in enumerate(models_order):
        sub = res_df[res_df["model"] == mname].set_index("dataset")
        vals = [float(sub.loc[d, "auc"]) for d in datasets]
        offset = (i - (n_m - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, w, label=mname, color=palette[i % len(palette)])
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.008,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=9.5)
    ax.set_ylim(0.35, 1.04)
    ax.set_ylabel("ROC-AUC", fontsize=10)
    ax.set_title("Full-Fundus vs YOLOv8s ROI-Crop vs Multi-Scale Ensemble (Cross-Dataset AUC)", fontsize=12, fontweight="bold")
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_base, thr_base = load_run_preds("resnet50_s384_seed42")
    df_full, thr_full = load_run_preds("resnet50_s384_seed42_eyepacs")
    df_roi1, thr_roi1 = load_run_preds("resnet50_s224_seed42_roi_eyepacs")

    second_candidates = [
        ("convnext_tiny_s224_seed42_roi_eyepacs", "ROI ConvNeXt-Tiny (224)"),
        ("efficientnet_b0_s224_seed42_roi_eyepacs", "ROI EffNet-B0 (224)"),
    ]
    second_run = None
    second_label = None
    for cand, lbl in second_candidates:
        if (config.OUTPUT_DIR / "runs" / cand / "preds.csv").exists():
            second_run, second_label = cand, lbl
            break
    if second_run is None:
        raise FileNotFoundError("No second ROI model run found!")
    df_roi2, thr_roi2 = load_run_preds(second_run)

    # Verify alignment across all prediction tables
    assert (df_base["name"] == df_full["name"]).all()
    assert (df_full["name"] == df_roi1["name"]).all()
    assert (df_roi1["name"] == df_roi2["name"]).all()

    base_df = df_full[["name", "source", "split", "label"]].copy()
    base_df["p_base"] = calibrate_prob(df_base["prob"].values, thr_base)
    base_df["p_full"] = calibrate_prob(df_full["prob"].values, thr_full)
    base_df["p_roi1"] = calibrate_prob(df_roi1["prob"].values, thr_roi1)
    base_df["p_roi2"] = calibrate_prob(df_roi2["prob"].values, thr_roi2)

    yolo_weights = next(
        (
            p
            for p in (
                config.ROOT / "weights" / "yolov8s_640_pretrained_best.pt",
                config.ROOT / "detection" / "runs" / "detect" / "yolov8s_640_pretrained" / "weights" / "best.pt",
                config.ROOT / "Computer Vision" / "runs" / "detect" / "yolov8s_640_pretrained" / "weights" / "best.pt",
            )
            if p.exists()
        ),
        config.ROOT / "Computer Vision" / "runs" / "detect" / "yolov8s_640_pretrained" / "weights" / "best.pt",
    )
    vcdr_df = compute_yolo_vcdr(
        config.OUTPUT_DIR / "splits_with_eyepacs.csv",
        config.OUTPUT_DIR / "yolo_vcdr_val_ext.csv",
        yolo_weights,
    )
    merged = base_df.merge(vcdr_df[["name", "yolo_vcdr"]], on="name", how="left")
    val_mask = merged["split"] == "val"
    val_vcdr_med = float(merged.loc[val_mask, "yolo_vcdr"].median())
    merged["vcdr_filled"] = merged["yolo_vcdr"].fillna(val_vcdr_med)

    # Ensembles (0.50 threshold on logit-shift calibrated probabilities)
    merged["p_ens2"] = 0.5 * merged["p_full"] + 0.5 * merged["p_roi1"]
    merged["p_ens3"] = (merged["p_full"] + merged["p_roi1"] + merged["p_roi2"]) / 3.0

    # Fit val-only logistic fusion of calibrated logits + YOLOv8s vCDR
    X_cols = np.column_stack(
        [
            logit_arr(merged["p_full"].values),
            logit_arr(merged["p_roi1"].values),
            logit_arr(merged["p_roi2"].values),
            merged["vcdr_filled"].values,
        ]
    )
    lr_clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    lr_clf.fit(X_cols[val_mask], merged.loc[val_mask, "label"].values)
    merged["p_ens3_vcdr"] = lr_clf.predict_proba(X_cols)[:, 1]
    thr_ens3_vcdr = youden_threshold(merged.loc[val_mask, "label"].values, merged.loc[val_mask, "p_ens3_vcdr"].values)
    print(f"Val-fitted Ens3+vCDR weights={np.round(lr_clf.coef_[0], 3)} intercept={lr_clf.intercept_[0]:.3f} thr={thr_ens3_vcdr:.3f}")

    all_rows = []
    specs = [
        ("Full ResNet-50 (384, base)", "p_base", 0.50),
        ("Full ResNet-50 (384, +EyePACS)", "p_full", 0.50),
        ("ROI ResNet-50 (224, +EyePACS)", "p_roi1", 0.50),
        (second_label, "p_roi2", 0.50),
        ("Ensemble-2 (Full + ROI R50)", "p_ens2", 0.50),
        ("Ensemble-3 (Full + ROI R50 + ROI 2nd)", "p_ens3", 0.50),
        ("Ensemble-3 + YOLOv8s vCDR", "p_ens3_vcdr", thr_ens3_vcdr),
    ]
    for label, col, thr in specs:
        all_rows.extend(evaluate_model_groups(merged, col, thr, label))

    res_df = pd.DataFrame(all_rows)
    out_csv = config.OUTPUT_DIR / "tables" / "multiscale_ensemble_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)

    pivot = res_df.pivot(index="model", columns="dataset", values="auc")[
        ["val (internal)", "REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "macro_mean (w/o G1020)", "external (w/o G1020)", "external (all)", "G1020"]
    ]
    print("\n=== AUC Comparison Across All Models & Ensembles ===")
    print(pivot.round(4).to_string())

    out_fig = config.OUTPUT_DIR / "figures" / "chart_multiscale_roi_comparison.png"
    plot_comparison(res_df, out_fig)
    print(f"\nSaved table: {out_csv}")
    print(f"Saved chart: {out_fig}")


if __name__ == "__main__":
    main()
