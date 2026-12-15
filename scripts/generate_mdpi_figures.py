"""Generate updated publication figures for MDPI revision from recomputed 3-seed & OOF results."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
CV_DIR = ROOT / "detection" if (ROOT / "detection").exists() else ROOT / "Computer Vision"
for p in (str(ROOT), str(CV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval_utils import box_iou_matrix

OUT_DIR = ROOT / "outputs" / "mdpi_revision"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]


def plot_fig1_ablations_and_3seed(t2_df: pd.DataFrame, state: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=180)

    # Panel A: Unfiltered mAP across ablations
    ax = axes[0]
    short_names = [
        m.replace("yolov8", "v8").replace("_pretrained", "").replace("frcnn_", "fr_") for m in t2_df["model"]
    ]
    x = np.arange(len(short_names))
    w = 0.36
    b1 = ax.bar(x - w / 2, t2_df["val_map_50"], w, label="Val mAP@0.5 (unfiltered)", color="#1f5a8a")
    b2 = ax.bar(x + w / 2, t2_df["val_map_50_95"], w, label="Val mAP@0.5:0.95 (unfiltered)", color="#6baed6")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("mAP")
    ax.set_title("(a) Ablations on PAPILA Val (Unfiltered mAP)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: 3-seed equalized 30-epoch test comparison (mean +- std)
    ax = axes[1]
    fr_list = [state["frcnn_seeds"][str(s)] for s in state["seeds"]]
    yo_list = [state["yolo_seeds"][str(s)] for s in state["seeds"]]

    def _stats(runs: list[dict], getter):
        vals = [getter(r) for r in runs]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    metrics_spec = [
        ("mAP@0.5", lambda r: r["test_metrics"]["map_50"]),
        ("mAP@0.5:0.95", lambda r: r["test_metrics"]["map_50_95"]),
        ("Precision", lambda r: r["test_metrics"]["precision"]),
        ("Recall", lambda r: r["test_metrics"]["recall"]),
        ("F1", lambda r: r["test_metrics"]["f1"]),
        ("Disc AP50:95", lambda r: r["test_metrics"]["per_class_map_50_95"].get("1", r["test_metrics"]["per_class_map_50_95"].get(1))),
        ("Cup AP50:95", lambda r: r["test_metrics"]["per_class_map_50_95"].get("2", r["test_metrics"]["per_class_map_50_95"].get(2))),
    ]
    labels = [m[0] for m in metrics_spec]
    fr_means = [_stats(fr_list, m[1])[0] for m in metrics_spec]
    fr_stds = [_stats(fr_list, m[1])[1] for m in metrics_spec]
    yo_means = [_stats(yo_list, m[1])[0] for m in metrics_spec]
    yo_stds = [_stats(yo_list, m[1])[1] for m in metrics_spec]

    x2 = np.arange(len(labels))
    b_fr = ax.bar(x2 - w / 2, fr_means, w, yerr=fr_stds, capsize=3, label="Faster R-CNN (30 ep, 3 seeds)", color="#d95f02", alpha=0.9)
    b_yo = ax.bar(x2 + w / 2, yo_means, w, yerr=yo_stds, capsize=3, label="YOLOv8s (30 ep, 3 seeds)", color="#1b9e77", alpha=0.9)
    for b, sd in zip(b_fr, fr_stds):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + sd + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    for b, sd in zip(b_yo, yo_stds):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + sd + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax.set_xticks(x2)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title("(b) Equalized 30-Epoch Test Benchmark (Mean ± SD, 3 Seeds)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_detector_3seed_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_3seed_learning_curves(state: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=180)
    seeds = state["seeds"]
    colors = {0: "#1f77b4", 1: "#ff7f0e", 42: "#2ca02c"}

    # Faster R-CNN train loss & val mAP (3 seeds, 30 epochs)
    for s in seeds:
        hpath = OUT_DIR / "runs_3seed" / "faster_rcnn" / f"frcnn_aug_t3_ep30_seed{s}" / "history.json"
        hist = json.loads(hpath.read_text(encoding="utf-8"))
        eps = [h["epoch"] for h in hist]
        axes[0, 0].plot(eps, [h["train_loss"] for h in hist], color=colors[s], lw=1.6, label=f"seed={s}")
        axes[0, 1].plot(eps, [h["val_map_50"] for h in hist], color=colors[s], lw=1.6, ls="-", label=f"seed={s} @0.5")
        axes[0, 1].plot(eps, [h["val_map_50_95"] for h in hist], color=colors[s], lw=1.4, ls=":")
    axes[0, 0].set_title("Faster R-CNN (30 ep): Training Total Loss", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set_title("Faster R-CNN (30 ep): Unfiltered Val mAP@0.5 & mAP@0.5:0.95", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("mAP")
    axes[0, 1].set_ylim(0, 1.02)
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend(fontsize=8, loc="lower right")

    # YOLOv8s train/val loss & val mAP (3 seeds, 30 epochs)
    for s in seeds:
        cpath = OUT_DIR / "runs_3seed" / "yolo" / f"yolov8s_640_ep30_seed{s}" / "results.csv"
        df = pd.read_csv(cpath)
        df.columns = [c.strip() for c in df.columns]
        ep = df["epoch"]
        tr_l = df["train/box_loss"] + df["train/cls_loss"]
        va_l = df["val/box_loss"] + df["val/cls_loss"]
        axes[1, 0].plot(ep, tr_l, color=colors[s], lw=1.6, ls="-", label=f"seed={s} train")
        axes[1, 0].plot(ep, va_l, color=colors[s], lw=1.4, ls="--", label=f"seed={s} val")
        axes[1, 1].plot(ep, df["metrics/mAP50(B)"], color=colors[s], lw=1.6, ls="-", label=f"seed={s} @0.5")
        axes[1, 1].plot(ep, df["metrics/mAP50-95(B)"], color=colors[s], lw=1.4, ls=":")
    axes[1, 0].set_title("YOLOv8s (30 ep): Train & Val (box + cls) Loss", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend(fontsize=7.5, ncol=2)
    axes[1, 1].set_title("YOLOv8s (30 ep): Val mAP@0.5 (solid) & mAP@0.5:0.95 (dotted)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("mAP")
    axes[1, 1].set_ylim(0, 1.02)
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend(fontsize=8, loc="lower right")

    plt.suptitle("Equalized 30-Epoch 3-Seed Learning Curves (PAPILA)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIG_DIR / "fig2_detector_3seed_learning_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_6_examples(state: dict) -> None:
    best_fr = max(state["frcnn_seeds"].values(), key=lambda r: r["val_best_f1"])
    best_yo = max(state["yolo_seeds"].values(), key=lambda r: r["val_best_f1"])
    fr_preds = {d["name"]: d for d in json.loads(Path(best_fr["test_preds_path"]).read_text())}
    yo_preds = {d["name"]: d for d in json.loads(Path(best_yo["test_preds_path"]).read_text())}
    ann = {r["name"]: r for r in json.loads((CV_DIR / "dataset" / "annotations.json").read_text()) if r["split"] == "test"}

    picks = [
        ("Success #1", "PAPILA-168"),
        ("Success #2", "PAPILA-66"),
        ("Success #3", "PAPILA-120"),
        ("Error #1", "PAPILA-233"),
        ("Error #2", "PAPILA-340"),
        ("Error #3", "PAPILA-167"),
    ]
    cls_col = {1: "#00FF66", 2: "#00E5FF"}
    cls_lbl = {1: "disc", 2: "cup"}

    fig, axes = plt.subplots(len(picks), 3, figsize=(11.5, 21.0), dpi=140)
    for row_i, (kind, name) in enumerate(picks):
        rec = ann[name]
        img = cv2.cvtColor(cv2.imread(rec["image_path"]), cv2.COLOR_BGR2RGB)
        gt_b = np.asarray(rec["boxes"], dtype=np.float32)
        gt_l = np.asarray(rec["labels"], dtype=np.int64)

        # Col 0: Ground Truth
        ax = axes[row_i, 0]
        ax.imshow(img)
        for b, lb in zip(gt_b, gt_l):
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], lw=2.0, edgecolor=cls_col[int(lb)], facecolor="none"))
        ax.set_title(f"[{kind}] {name}\nGT (patient={rec['patient_id']})", fontsize=9, fontweight="bold")
        ax.axis("off")

        for col_i, (title_p, p_dict, thr) in enumerate([
            ("Faster R-CNN (30 ep)", fr_preds[name], best_fr["selected_score_thresh"]),
            ("YOLOv8s (30 ep)", yo_preds[name], best_yo["selected_conf"]),
        ], start=1):
            ax = axes[row_i, col_i]
            ax.imshow(img)
            pb = np.asarray(p_dict["pred_boxes"], dtype=np.float32).reshape(-1, 4)
            pl = np.asarray(p_dict["pred_labels"], dtype=np.int64)
            ps = np.asarray(p_dict["pred_scores"], dtype=np.float32)
            keep = ps >= thr
            pb, pl, ps = pb[keep], pl[keep], ps[keep]
            ious = {}
            for cid in (1, 2):
                pm, gm = pl == cid, gt_l == cid
                ious[cid] = float(box_iou_matrix(pb[pm], gt_b[gm]).max()) if (pm.any() and gm.any()) else 0.0
            for b, lb, sc in zip(pb, pl, ps):
                ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], lw=2.0, edgecolor=cls_col[int(lb)], facecolor="none"))
                ax.text(b[0], max(4, b[1] - 4), f"{cls_lbl[int(lb)]}:{sc:.2f}", color=cls_col[int(lb)], fontsize=7, fontweight="bold", bbox=dict(facecolor="black", alpha=0.65, pad=1, edgecolor="none"))
            ax.set_title(f"{title_p} (thr={thr})\nIoU disc={ious[1]:.2f}, cup={ious[2]:.2f} (n={len(pb)})", fontsize=9)
            ax.axis("off")

    plt.suptitle("Test Predictions (30-Epoch Val-F1 Tuned Detectors)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.988])
    plt.savefig(FIG_DIR / "fig3_test_predictions_val_f1.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_classification_primary(t5_df: pd.DataFrame) -> None:
    models = [
        ("Full ResNet-50 (384, +EyePACS, TTA)", "Full ResNet-50 (384, TTA)", "#4a90d9"),
        ("YOLOv8s ROI ResNet-50 (224, TTA)", "YOLOv8s ROI ResNet-50 (224, TTA)", "#2ca02c"),
        ("YOLOv8s ROI ConvNeXt-Tiny (224, TTA)", "YOLOv8s ROI ConvNeXt-Tiny (224, TTA)", "#9467bd"),
        ("Ensemble-3 + YOLOv8s vCDR (OOF, TTA)", "Ens-3 + YOLOv8s vCDR (OOF)", "#17becf"),
        ("Grand Ensemble-4 (TTA)", "Grand Ensemble-4 (TTA)", "#d62728"),
        ("Grand Ensemble-4 + U-Net 5BM (OOF)", "Grand Ens-4 + U-Net 5BM (OOF)", "#ff7f0e"),
    ]
    datasets = [
        ("val (internal)", "Val\n(int, N=1,156)"),
        ("External Primary (w/o PAPILA, G1020)", "Ext Primary\n(w/o PAPILA/G1020\nN=1,551)"),
        ("REFUGE1", "REFUGE1\n(N=800)"),
        ("ORIGA", "ORIGA\n(N=650)"),
        ("DRISHTI", "DRISHTI\n(N=101)"),
        ("PAPILA (ext sensitivity)", "PAPILA\n(sens., N=420)"),
        ("G1020 (label audit)", "G1020\n(audit, N=1,020)"),
    ]

    fig, ax = plt.subplots(figsize=(14.0, 5.6), dpi=180)
    x = np.arange(len(datasets))
    n_m = len(models)
    w = 0.82 / n_m

    for i, (m_key, m_lbl, col) in enumerate(models):
        sub = t5_df[t5_df["model"] == m_key].set_index("dataset")
        vals, lo_err, hi_err = [], [], []
        for d_key, _ in datasets:
            v = float(sub.loc[d_key, "auc"])
            ci = ast.literal_eval(sub.loc[d_key, "auc_ci95"])
            vals.append(v)
            lo_err.append(max(0.0, v - ci[0]))
            hi_err.append(max(0.0, ci[1] - v))
        offset = (i - (n_m - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, w, yerr=[lo_err, hi_err], capsize=2, label=m_lbl, color=col, alpha=0.92, error_kw={"lw": 0.8})
        for b, h_e in zip(bars, hi_err):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + h_e + 0.008, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([d[1] for d in datasets], fontsize=8.8)
    ax.set_ylim(0.38, 1.13)
    ax.set_ylabel("ROC-AUC (with 95% Cluster Bootstrap CI)")
    ax.set_title("Cross-Dataset Generalization: Full-Frame vs YOLOv8s ROI vs OOF Multi-Scale Ensembles", fontsize=11.5, fontweight="bold")
    ax.axhline(0.5, color="#888888", ls="--", lw=0.9, alpha=0.7)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_classification_oof_primary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    state = json.loads((OUT_DIR / "detector_3seed_results.json").read_text(encoding="utf-8"))
    t2_df = pd.read_csv(OUT_DIR / "table2_ablations_unfiltered.csv")
    t5_df = pd.read_csv(OUT_DIR / "table5_classification_oof_primary.csv")

    plot_fig1_ablations_and_3seed(t2_df, state)
    plot_fig2_3seed_learning_curves(state)
    plot_fig3_6_examples(state)
    shutil.copy2(ROOT / "outputs" / "figures" / "roi_crop_montage.jpg", FIG_DIR / "fig4_roi_crop_montage.jpg")
    plot_fig5_classification_primary(t5_df)
    shutil.copy2(ROOT / "outputs" / "figures" / "webapp_ui_clinical_analysis.png", FIG_DIR / "fig6_webapp_ui.png")
    print("[✓] Generated all 6 MDPI revision figures in", FIG_DIR)


if __name__ == "__main__":
    main()
