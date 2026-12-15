"""Recompute and verify all paper metrics (GT-mask vCDR, latency benchmark) and generate NIRM figures."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from webapp.service import service

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8


def _parse_mean_from_summary(val: str) -> float:
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)", str(val))
    return float(m.group(1)) if m else float("nan")


def compute_gt_vcdr_table() -> pd.DataFrame:
    sp = pd.read_csv(config.SPLITS_CSV)
    ext = sp[sp["split"] == "external"]
    rows = []
    for src in ["REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "G1020"]:
        sub = ext[ext["source"] == src]
        vals, ys = [], []
        for _, r in sub.iterrows():
            od_p = config.DATA_DIR / "optic-disc" / "optic-disc" / f"{r['name']}.png"
            oc_p = config.DATA_DIR / "optic-cup" / "optic-cup" / f"{r['name']}.png"
            if not od_p.exists() or not oc_p.exists():
                continue
            od = cv2.imread(str(od_p), cv2.IMREAD_GRAYSCALE)
            oc = cv2.imread(str(oc_p), cv2.IMREAD_GRAYSCALE)
            if od is None or oc is None:
                continue
            yd = np.where(od > 127)[0]
            yc = np.where(oc > 127)[0]
            if len(yd) == 0 or len(yc) == 0:
                continue
            vcdr = float(yc.max() - yc.min() + 1) / float(yd.max() - yd.min() + 1)
            vals.append(vcdr)
            ys.append(int(r["label"]))
        vals_arr = np.asarray(vals, dtype=np.float64)
        ys_arr = np.asarray(ys, dtype=np.int64)
        auc = float(roc_auc_score(ys_arr, vals_arr))
        norm = vals_arr[ys_arr == 0]
        gl = vals_arr[ys_arr == 1]
        rows.append(
            {
                "source": src,
                "n_valid": int(len(vals_arr)),
                "auc": round(auc, 4),
                "normal_mean": round(float(norm.mean()), 4),
                "normal_std": round(float(norm.std()), 4),
                "glaucoma_mean": round(float(gl.mean()), 4),
                "glaucoma_std": round(float(gl.std()), 4),
            }
        )
    out_df = pd.DataFrame(rows)
    out_csv = config.OUTPUT_DIR / "tables" / "vcdr_diagnostic.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"[✓] Saved GT-mask vCDR diagnostic: {out_csv}")
    print(out_df.to_string(index=False))

    unet_p = config.OUTPUT_DIR / "unet_biomarkers_val_ext.csv"
    if unet_p.exists():
        udf = pd.read_csv(unet_p)
        print("\n[Info] U-Net predicted vCDR AUC on external benchmarks:")
        for src in ["REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "G1020"]:
            g = udf[(udf["source"] == src)].dropna(subset=["unet_vcdr"])
            if len(g) > 10 and g["label"].nunique() == 2:
                print(f"  {src:10s}: n={len(g):4d} | unet_vcdr_auc={roc_auc_score(g['label'], g['unet_vcdr']):.4f}")
    return out_df


def run_latency_benchmark(n_runs: int = 3) -> dict:
    sample_path = config.ROOT / "webapp" / "static" / "samples" / "REFUGE1_glaucoma.png"
    img = service.preprocess_image(sample_path.read_bytes(), size=384)

    # Warmup
    _ = service.predict(img, model_name="resnet50")
    _ = service.generate_xai_maps(img, model_name="resnet50", methods=["gradcampp", "gradcam", "lime", "shap"])

    pred_times = []
    method_times = {m: [] for m in ["gradcampp", "gradcam", "lime", "shap"]}
    total_xai_times = []

    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = service.predict(img, model_name="resnet50")
        pred_times.append(time.perf_counter() - t0)

        tx0 = time.perf_counter()
        for m in ["gradcampp", "gradcam", "lime", "shap"]:
            tm0 = time.perf_counter()
            _ = service.generate_xai_maps(img, model_name="resnet50", methods=[m])
            method_times[m].append(time.perf_counter() - tm0)
        total_xai_times.append(time.perf_counter() - tx0)

    res = {
        "device": str(service.device),
        "n_runs": n_runs,
        "sample_image": str(sample_path.relative_to(config.ROOT)),
        "predict_grand_ensemble4_tta_sec": round(float(np.mean(pred_times)), 3),
        "xai_gradcampp_sec": round(float(np.mean(method_times["gradcampp"])), 3),
        "xai_gradcam_sec": round(float(np.mean(method_times["gradcam"])), 3),
        "xai_lime_sec": round(float(np.mean(method_times["lime"])), 3),
        "xai_shap_sec": round(float(np.mean(method_times["shap"])), 3),
        "xai_all_4_methods_sec": round(float(np.mean(total_xai_times)), 3),
        "end_to_end_sec": round(float(np.mean(pred_times) + np.mean(total_xai_times)), 3),
    }
    out_json = config.OUTPUT_DIR / "tables" / "latency_benchmark.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[✓] Saved latency benchmark: {out_json}")
    print(json.dumps(res, indent=2))
    return res


def plot_fig1_ensemble_auc() -> Path:
    ge = pd.read_csv(config.OUTPUT_DIR / "tables" / "grand_ensemble_comparison.csv")
    p3 = pd.read_csv(config.OUTPUT_DIR / "tables" / "phase3_summary.csv")

    # Extract EfficientNet-B0 @224 baseline from phase3_summary
    eff224_row = p3[p3["model"].str.contains("224", na=False)].iloc[0]
    eff224_vals = [
        float(eff224_row["val (internal)"]),
        float(eff224_row["REFUGE1"]),
        float(eff224_row["DRISHTI"]),
        float(eff224_row["ORIGA"]),
        float(eff224_row["PAPILA"]),
        float(eff224_row["external excl. G1020"]),
    ]

    datasets_ge = ["val (internal)", "REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "external (w/o G1020)"]
    x_labels = ["Внутр. Val", "REFUGE1", "DRISHTI-GS", "ORIGA", "PAPILA", "Внешн.\n(без G1020)"]

    stages = [
        ("Baseline EffNet-B0 (224)", eff224_vals, "#94A3B8"),
        ("Full ResNet-50 (384)", None, "#60A5FA"),
        ("ROI ResNet-50 (224, TTA)", None, "#34D399"),
        ("ROI ConvNeXt-Tiny (224, TTA)", None, "#A78BFA"),
        ("Grand Ensemble-4 (TTA)", None, "#2563EB"),
    ]

    ge_map = {
        "Full ResNet-50 (384)": "Full ResNet-50 (384, base)",
        "ROI ResNet-50 (224, TTA)": "ROI ResNet-50 (224, TTA)",
        "ROI ConvNeXt-Tiny (224, TTA)": "ROI ConvNeXt-Tiny (224, TTA)",
        "Grand Ensemble-4 (TTA)": "Grand Ensemble-4 (TTA)",
    }

    fig, ax = plt.subplots(figsize=(7.4, 3.2), dpi=300)
    x = np.arange(len(x_labels))
    w = 0.16

    for i, (label, preset_vals, color) in enumerate(stages):
        if preset_vals is None:
            sub = ge[ge["model"] == ge_map[label]].set_index("dataset")
            vals = [float(sub.loc[d, "auc"]) for d in datasets_ge]
        else:
            vals = preset_vals
        offset = (i - (len(stages) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, w, label=label, color=color, edgecolor="none", zorder=3)
        if label in ("Baseline EffNet-B0 (224)", "Grand Ensemble-4 (TTA)"):
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + 0.006,
                    f"{b.get_height():.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold" if "Grand" in label else "normal",
                    color="#1E3A8A" if "Grand" in label else "#475569",
                    rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5, fontweight="bold", color="#1E293B")
    ax.set_ylim(0.64, 1.04)
    ax.set_ylabel("ROC-AUC", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.set_title("Прогрессия кросс-датасет генерализации: от 224 px к Grand Ensemble-4", fontsize=10, fontweight="bold", color="#0F172A", pad=32)
    ax.axhline(0.90, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.65, label="Целевой порог (0.90 AUC)")
    ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax.legend(
        fontsize=6.9,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )
    plt.tight_layout()

    out_path = config.OUTPUT_DIR / "figures" / "nirm_fig1_ensemble_auc.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved Figure 1: {out_path}")
    return out_path


def plot_fig2_vcdr_anomaly(vcdr_df: pd.DataFrame) -> Path:
    label_map = {
        "REFUGE1": "REFUGE1\n(n=800)",
        "DRISHTI": "DRISHTI-GS\n(n=101)",
        "ORIGA": "ORIGA\n(n=650)",
        "PAPILA": "PAPILA\n(n=420)",
        "G1020": "G1020\n(n=790, аномалия)",
    }
    sub = vcdr_df.set_index("source").loc[["REFUGE1", "DRISHTI", "ORIGA", "PAPILA", "G1020"]]
    labels = [label_map[s] for s in sub.index]
    aucs = sub["auc"].to_numpy(dtype=float)
    colors = ["#10B981" if s != "G1020" else "#EF4444" for s in sub.index]

    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=300)
    bars = ax.bar(labels, aucs, width=0.46, color=colors, edgecolor="none", zorder=3)
    ax.axhline(0.50, color="#64748B", linestyle="--", linewidth=1.2, label="Случайное угадывание (AUC = 0.50)")
    ax.set_ylabel("AUC(vCDR, диагноз)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.set_title("Диагностика разметки: разделительная способность индекса vCDR по эталонным маскам", fontsize=10, fontweight="bold", color="#0F172A", pad=8)
    ax.set_ylim(0.0, 1.06)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    for b in bars:
        h = b.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(b.get_x() + b.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#B91C1C" if h < 0.60 else "#0F172A",
        )

    plt.tight_layout()
    out_path = config.OUTPUT_DIR / "figures" / "nirm_fig2_vcdr_anomaly.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved Figure 2: {out_path}")
    return out_path


def plot_fig3_xai_coupling() -> Path:
    r50 = pd.read_csv(config.OUTPUT_DIR / "tables" / "xai_summary_resnet50_s384_seed42.csv").set_index("method")
    eff = pd.read_csv(config.OUTPUT_DIR / "tables" / "xai_summary_efficientnet_b0_s384_seed42.csv").set_index("method")

    methods = ["gradcampp", "gradcam", "shap", "lime", "random"]
    m_labels = ["Grad-CAM++", "Grad-CAM", "SHAP", "LIME", "Random"]

    r50_enr = [_parse_mean_from_summary(r50.loc[m, "enrichment"]) for m in methods]
    eff_enr = [_parse_mean_from_summary(eff.loc[m, "enrichment"]) for m in methods]
    r50_pt = [100.0 * _parse_mean_from_summary(r50.loc[m, "pointing"]) for m in methods]
    eff_pt = [100.0 * _parse_mean_from_summary(eff.loc[m, "pointing"]) for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15), dpi=300)
    x = np.arange(len(methods))
    w = 0.37

    # Panel A: Enrichment
    b1 = ax1.bar(x - w / 2, r50_enr, w, label="ResNet-50", color="#2563EB", zorder=3)
    b2 = ax1.bar(x + w / 2, eff_enr, w, label="EfficientNet-B0", color="#10B981", zorder=3)
    ax1.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.0, label="Базовый уровень (1.0x)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels, fontsize=7.8, rotation=15)
    ax1.set_ylim(0, 11.8)
    ax1.set_ylabel("Enrichment Ratio (x)", fontsize=9, fontweight="bold", color="#1E293B")
    ax1.set_title("(а) Концентрация на ДЗН (Enrichment)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax1.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax1.legend(fontsize=7.0, loc="upper right", frameon=True, facecolor="white")

    # Panel B: Pointing Game
    b3 = ax2.bar(x - w / 2, r50_pt, w, label="ResNet-50", color="#2563EB", zorder=3)
    b4 = ax2.bar(x + w / 2, eff_pt, w, label="EfficientNet-B0", color="#10B981", zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=7.8, rotation=15)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Pointing Game (%)", fontsize=9, fontweight="bold", color="#1E293B")
    ax2.set_title("(б) Точность наведения (Pointing Game)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    for b in list(b3) + list(b4):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")

    plt.suptitle("Закон структурного сопряжения архитектуры CNN и метода XAI (N = 160)", fontsize=10, fontweight="bold", color="#0F172A", y=1.01)
    plt.tight_layout()
    out_path = config.OUTPUT_DIR / "figures" / "nirm_fig3_xai_coupling.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved Figure 3: {out_path}")
    return out_path


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots-only", action="store_true")
    args = ap.parse_args()

    if args.plots_only:
        vcdr_df = pd.read_csv(config.OUTPUT_DIR / "tables" / "vcdr_diagnostic.csv")
    else:
        vcdr_df = compute_gt_vcdr_table()
        run_latency_benchmark(n_runs=3)
    plot_fig1_ensemble_auc()
    plot_fig2_vcdr_anomaly(vcdr_df)
    plot_fig3_xai_coupling()


if __name__ == "__main__":
    main()
