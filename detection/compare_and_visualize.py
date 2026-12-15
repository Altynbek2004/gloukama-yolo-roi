"""Step 5: Generate comparison tables, learning curves, experiment charts, and 6 prediction examples."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval_utils import box_iou_matrix

CV_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CV_DIR / "results"
VIS_DIR = CV_DIR / "visualizations"

CLS_COLORS = {1: "#00FF66", 2: "#00E5FF"}
CLS_SHORT = {1: "disc", 2: "cup"}


def image_eval_details(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, score_thresh: float):
    """Return filtered predictions plus per-class best IoU and detection counts."""
    pb = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    pl = np.asarray(pred_labels, dtype=np.int64)
    ps = np.asarray(pred_scores, dtype=np.float32)
    keep = ps >= score_thresh
    pb, pl, ps = pb[keep], pl[keep], ps[keep]

    gb = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    gl = np.asarray(gt_labels, dtype=np.int64)

    cls_ious = {}
    cls_counts = {}
    for cid in (1, 2):
        gm = gl == cid
        pm = pl == cid
        cls_counts[cid] = int(pm.sum())
        if pm.sum() == 0 or gm.sum() == 0:
            cls_ious[cid] = 0.0
        else:
            ious = box_iou_matrix(pb[pm], gb[gm])
            cls_ious[cid] = float(ious.max())
    mean_iou = 0.5 * (cls_ious[1] + cls_ious[2])
    extra_boxes = max(0, cls_counts[1] - 1) + max(0, cls_counts[2] - 1)
    missed = int(cls_counts[1] == 0) + int(cls_counts[2] == 0)
    return pb, pl, ps, cls_ious, mean_iou, extra_boxes, missed


def plot_training_curves(frcnn_res: dict, yolo_res: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)

    # Panel 1: Faster R-CNN Train Loss
    ax = axes[0, 0]
    styles = {
        "frcnn_base_t3_noaug": ("Base (t=3, no aug)", "#1f77b4", "-"),
        "frcnn_frozen_t1_noaug": ("Frozen (t=1, no aug)", "#ff7f0e", "--"),
        "frcnn_aug_t3": ("Aug (t=3, flip+jitter)", "#2ca02c", "-."),
    }
    for run in frcnn_res["runs"]:
        lbl, col, ls = styles.get(run["name"], (run["name"], "#333333", "-"))
        eps = [h["epoch"] for h in run["history"]]
        losses = [h["train_loss"] for h in run["history"]]
        ax.plot(eps, losses, label=lbl, color=col, linestyle=ls, marker="o", markersize=3.5, linewidth=1.8)
    ax.set_title("Faster R-CNN: Training Total Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sum of 4 Losses")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Faster R-CNN Val mAP
    ax = axes[0, 1]
    for run in frcnn_res["runs"]:
        lbl, col, ls = styles.get(run["name"], (run["name"], "#333333", "-"))
        eps = [h["epoch"] for h in run["history"]]
        m50 = [h["val_map_50"] for h in run["history"]]
        m95 = [h["val_map_50_95"] for h in run["history"]]
        ax.plot(eps, m50, label=f"{lbl} mAP@0.5", color=col, linestyle="-", linewidth=1.8)
        ax.plot(eps, m95, label=f"{lbl} mAP@0.5:0.95", color=col, linestyle=":", linewidth=1.6)
    ax.set_title("Faster R-CNN: Validation mAP", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    # Panel 3: YOLO Train/Val Losses (Best vs Baseline)
    ax = axes[1, 0]
    best_yolo_name = yolo_res["best_run_name"]
    show_names = ["yolov8n_640_pretrained"]
    if best_yolo_name != "yolov8n_640_pretrained":
        show_names.append(best_yolo_name)
    if any(r["name"] == "yolov8n_640_scratch" for r in yolo_res["runs"]):
        show_names.append("yolov8n_640_scratch")

    y_colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for idx, rname in enumerate(show_names):
        run = next(r for r in yolo_res["runs"] if r["name"] == rname)
        df = pd.read_csv(run["results_csv"])
        df.columns = [c.strip() for c in df.columns]
        ep = df["epoch"]
        tr_loss = df["train/box_loss"] + df["train/cls_loss"]
        va_loss = df["val/box_loss"] + df["val/cls_loss"]
        c = y_colors[idx % len(y_colors)]
        ax.plot(ep, tr_loss, label=f"{rname} train", color=c, linestyle="-", linewidth=1.6)
        ax.plot(ep, va_loss, label=f"{rname} val", color=c, linestyle="--", linewidth=1.5)
    ax.set_title("YOLOv8: Train & Val (box + cls) Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0, 6.0)
    ax.text(0.52, 0.52, "Note: scratch val loss\nspiked to ~396 at ep 6–7", transform=ax.transAxes, fontsize=7.5, color="#d62728", bbox=dict(facecolor="white", alpha=0.8, edgecolor="#d62728", boxstyle="round,pad=0.3"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 4: YOLO Val mAP Curves
    ax = axes[1, 1]
    all_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728"]
    for idx, run in enumerate(yolo_res["runs"]):
        df = pd.read_csv(run["results_csv"])
        df.columns = [c.strip() for c in df.columns]
        c = all_colors[idx % len(all_colors)]
        ax.plot(df["epoch"], df["metrics/mAP50(B)"], label=f"{run['name']} @0.5", color=c, linestyle="-", linewidth=1.6)
        ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], color=c, linestyle=":", linewidth=1.3)
    ax.set_title("YOLOv8: Validation mAP@0.5 (solid) & mAP@0.5:0.95 (dotted)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower right")

    plt.suptitle("Learning Curves: Faster R-CNN vs YOLOv8 (PAPILA Patient-Grouped Split)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(VIS_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_experiments_comparison(frcnn_res: dict, yolo_res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    # Left: Faster R-CNN training + NMS ablations
    ax = axes[0]
    labels, m50, m95 = [], [], []
    for r in frcnn_res["runs"]:
        short = r["name"].replace("frcnn_", "")
        labels.append(short)
        m50.append(r["best_val_map_50"])
        m95.append(r["best_val_map_50_95"])
    for item in frcnn_res["nms_sweep_val"]:
        labels.append(f"nms={item['box_nms_thresh']}")
        m50.append(item["map_50"])
        m95.append(item["map_50_95"])

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, m50, w, label="Val mAP@0.5", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, m95, w, label="Val mAP@0.5:0.95", color="#6baed6")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_title("Faster R-CNN Ablations (Backbone, Aug, NMS)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation mAP")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Right: YOLOv8 ablations
    ax = axes[1]
    ylabels, ym50, ym95 = [], [], []
    for r in yolo_res["runs"]:
        short = r["name"].replace("yolov8", "v8").replace("_pretrained", "")
        ylabels.append(short)
        ym50.append(r["val_map_50_unified"])
        ym95.append(r["val_map_50_95_unified"])

    x2 = np.arange(len(ylabels))
    b3 = ax.bar(x2 - w / 2, ym50, w, label="Val mAP@0.5", color="#1b7837")
    b4 = ax.bar(x2 + w / 2, ym95, w, label="Val mAP@0.5:0.95", color="#74c476")
    for bar in list(b3) + list(b4):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(ylabels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_title("YOLOv8 Ablations (Size, Resolution, Scratch)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation mAP")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(VIS_DIR / "experiments_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_boxes_on_ax(ax, rgb, boxes, labels, scores=None, title="", subtitle=""):
    ax.imshow(rgb)
    for idx, (box, lbl) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = box
        col = CLS_COLORS.get(int(lbl), "#FFD700")
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.9, edgecolor=col, facecolor="none")
        ax.add_patch(rect)
        tag = CLS_SHORT.get(int(lbl), str(lbl))
        if scores is not None:
            tag = f"{tag}:{scores[idx]:.2f}"
        y_txt = max(12, y1 - 4) if int(lbl) == 1 else min(rgb.shape[0] - 5, y2 + 12)
        ax.text(
            x1,
            y_txt,
            tag,
            color=col,
            fontsize=7.0,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.65, pad=1.0, edgecolor="none"),
        )
    full_title = f"{title}\n{subtitle}" if subtitle else title
    ax.set_title(full_title, fontsize=8.5)
    ax.axis("off")


def select_and_plot_6_examples(frcnn_preds, yolo_preds, frcnn_thr: float, yolo_thr: float) -> list[dict]:
    scored = []
    for fp, yp in zip(frcnn_preds, yolo_preds):
        assert fp["name"] == yp["name"]
        f_pb, f_pl, f_ps, f_ious, f_mean, f_extra, f_miss = image_eval_details(
            fp["gt_boxes"], fp["gt_labels"], fp["pred_boxes"], fp["pred_labels"], fp["pred_scores"], frcnn_thr
        )
        y_pb, y_pl, y_ps, y_ious, y_mean, y_extra, y_miss = image_eval_details(
            yp["gt_boxes"], yp["gt_labels"], yp["pred_boxes"], yp["pred_labels"], yp["pred_scores"], yolo_thr
        )
        gt_cup = fp["gt_boxes"][1]
        cup_area = (gt_cup[2] - gt_cup[0]) * (gt_cup[3] - gt_cup[1])
        combined_mean = 0.5 * (f_mean + y_mean)
        error_severity = (1.0 - min(f_mean, y_mean)) + 0.35 * (f_miss + y_miss) + 0.15 * (f_extra + y_extra)
        scored.append(
            {
                "name": fp["name"],
                "patient_id": fp["patient_id"],
                "types": fp["types"],
                "image_path": fp["image_path"],
                "gt_boxes": fp["gt_boxes"],
                "gt_labels": fp["gt_labels"],
                "cup_area": cup_area,
                "f_pb": f_pb,
                "f_pl": f_pl,
                "f_ps": f_ps,
                "f_ious": f_ious,
                "f_mean": f_mean,
                "f_miss": f_miss,
                "f_extra": f_extra,
                "y_pb": y_pb,
                "y_pl": y_pl,
                "y_ps": y_ps,
                "y_ious": y_ious,
                "y_mean": y_mean,
                "y_miss": y_miss,
                "y_extra": y_extra,
                "combined_mean": combined_mean,
                "error_severity": error_severity,
            }
        )

    # Pick 3 top successes (distinct patients, no misses/extras)
    clean_success = [s for s in scored if s["f_miss"] == 0 and s["y_miss"] == 0 and s["f_extra"] == 0 and s["y_extra"] == 0]
    clean_success.sort(key=lambda s: s["combined_mean"], reverse=True)
    selected_success, used_pids = [], set()
    for s in clean_success:
        if s["patient_id"] not in used_pids:
            selected_success.append(s)
            used_pids.add(s["patient_id"])
        if len(selected_success) == 3:
            break
    if len(selected_success) < 3:
        for s in sorted(scored, key=lambda x: x["combined_mean"], reverse=True):
            if s["name"] not in {x["name"] for x in selected_success}:
                selected_success.append(s)
            if len(selected_success) == 3:
                break

    # Pick 3 worst error / difficult cases (distinct patients, not in success)
    used_names = {s["name"] for s in selected_success}
    scored_err = sorted([s for s in scored if s["name"] not in used_names], key=lambda s: s["error_severity"], reverse=True)
    selected_errors = []
    for s in scored_err:
        if s["patient_id"] not in used_pids:
            selected_errors.append(s)
            used_pids.add(s["patient_id"])
        if len(selected_errors) == 3:
            break
    if len(selected_errors) < 3:
        for s in scored_err:
            if s["name"] not in {x["name"] for x in selected_errors}:
                selected_errors.append(s)
            if len(selected_errors) == 3:
                break

    examples = [(True, s) for s in selected_success] + [(False, s) for s in selected_errors]

    fig, axes = plt.subplots(6, 3, figsize=(11.0, 17.5), dpi=140)
    summary_rows = []
    for row_idx, (is_ok, item) in enumerate(examples):
        rgb = cv2.cvtColor(cv2.imread(item["image_path"]), cv2.COLOR_BGR2RGB)
        kind = f"Success #{row_idx + 1}" if is_ok else f"Error #{row_idx - 2}"
        diag_str = {0: "Normal", 1: "Glaucoma", -1: "Suspect"}.get(item["types"], "Unknown")

        draw_boxes_on_ax(
            axes[row_idx, 0],
            rgb,
            item["gt_boxes"],
            item["gt_labels"],
            title=f"[{kind}] {item['name']} ({diag_str})",
            subtitle=f"GT | cup_area={int(item['cup_area'])} px²",
        )
        draw_boxes_on_ax(
            axes[row_idx, 1],
            rgb,
            item["f_pb"],
            item["f_pl"],
            item["f_ps"],
            title="Faster R-CNN",
            subtitle=f"IoU disc={item['f_ious'][1]:.2f}, cup={item['f_ious'][2]:.2f} (n={len(item['f_pb'])})",
        )
        draw_boxes_on_ax(
            axes[row_idx, 2],
            rgb,
            item["y_pb"],
            item["y_pl"],
            item["y_ps"],
            title="YOLOv8",
            subtitle=f"IoU disc={item['y_ious'][1]:.2f}, cup={item['y_ious'][2]:.2f} (n={len(item['y_pb'])})",
        )
        summary_rows.append(
            {
                "kind": kind,
                "name": item["name"],
                "patient_id": item["patient_id"],
                "diagnosis": diag_str,
                "cup_area_px2": int(item["cup_area"]),
                "frcnn_disc_iou": round(item["f_ious"][1], 3),
                "frcnn_cup_iou": round(item["f_ious"][2], 3),
                "frcnn_n_det": int(len(item["f_pb"])),
                "yolo_disc_iou": round(item["y_ious"][1], 3),
                "yolo_cup_iou": round(item["y_ious"][2], 3),
                "yolo_n_det": int(len(item["y_pb"])),
            }
        )

    plt.suptitle("Test Set Predictions: 3 Successful vs 3 Error/Difficult Cases", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(VIS_DIR / "predictions_6_examples.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return summary_rows


def main() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    frcnn_res = json.loads((RESULTS_DIR / "frcnn_results.json").read_text(encoding="utf-8"))
    yolo_res = json.loads((RESULTS_DIR / "yolo_results.json").read_text(encoding="utf-8"))
    frcnn_preds = json.loads((RESULTS_DIR / "frcnn_test_preds.json").read_text(encoding="utf-8"))
    yolo_preds = json.loads((RESULTS_DIR / "yolo_test_preds.json").read_text(encoding="utf-8"))

    plot_training_curves(frcnn_res, yolo_res)
    plot_experiments_comparison(frcnn_res, yolo_res)

    best_yolo_run = next(r for r in yolo_res["runs"] if r["name"] == yolo_res["best_run_name"])
    cm_src = Path(best_yolo_run["confusion_matrix_path"])
    if cm_src.exists():
        shutil.copy2(cm_src, VIS_DIR / "yolo_confusion_matrix.png")

    ex_rows = select_and_plot_6_examples(
        frcnn_preds,
        yolo_preds,
        frcnn_thr=frcnn_res["selected_score_thresh"],
        yolo_thr=yolo_res["selected_conf"],
    )

    comp = {
        "frcnn": {
            "best_run": frcnn_res["best_run_name"],
            "score_thresh": frcnn_res["selected_score_thresh"],
            "nms_thresh": frcnn_res["selected_nms_thresh"],
            "map_50": frcnn_res["test_metrics"]["map_50"],
            "map_50_95": frcnn_res["test_metrics"]["map_50_95"],
            "precision": frcnn_res["test_metrics"]["precision"],
            "recall": frcnn_res["test_metrics"]["recall"],
            "f1": frcnn_res["test_metrics"]["f1"],
            "per_class_map_50": frcnn_res["test_metrics"]["per_class_map_50"],
            "per_class_map_50_95": frcnn_res["test_metrics"]["per_class_map_50_95"],
            "per_class_pr": frcnn_res["test_metrics"]["per_class_pr"],
            "inference_ms_per_img": frcnn_res["inference_ms_per_img"],
            "train_time_min": frcnn_res["train_time_min"],
            "model_size_mb": frcnn_res["model_size_mb"],
            "device": frcnn_res["device"],
        },
        "yolo": {
            "best_run": yolo_res["best_run_name"],
            "conf_thresh": yolo_res["selected_conf"],
            "iou_thresh": yolo_res["selected_iou"],
            "map_50": yolo_res["test_metrics"]["map_50"],
            "map_50_95": yolo_res["test_metrics"]["map_50_95"],
            "precision": yolo_res["test_metrics"]["precision"],
            "recall": yolo_res["test_metrics"]["recall"],
            "f1": yolo_res["test_metrics"]["f1"],
            "per_class_map_50": yolo_res["test_metrics"]["per_class_map_50"],
            "per_class_map_50_95": yolo_res["test_metrics"]["per_class_map_50_95"],
            "per_class_pr": yolo_res["test_metrics"]["per_class_pr"],
            "inference_ms_per_img": yolo_res["inference_ms_per_img"],
            "train_time_min": yolo_res["train_time_min"],
            "model_size_mb": yolo_res["model_size_mb"],
            "device": yolo_res["device"],
            "native_test_map50": yolo_res["native_test_map50"],
            "native_test_map50_95": yolo_res["native_test_map50_95"],
        },
        "examples_6": ex_rows,
    }
    (RESULTS_DIR / "comparison_summary.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print("Generated all comparison charts and 6 prediction examples.")
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
