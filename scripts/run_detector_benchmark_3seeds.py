"""Equalized 3-seed (30 epochs) YOLOv8s vs Faster R-CNN benchmark for MDPI revision.

Implements:
- Unfiltered mAP@0.5 and mAP@0.5:0.95 (no confidence cutoff) via eval_utils.
- Joint threshold selection on val (NMS/IoU x score/conf) maximizing val F1.
- Equal 30-epoch training across 3 seeds (0, 1, 42) for both detectors.
- Patient-level cluster bootstrap 95% CIs (36 unique test patients in PAPILA).
- Re-evaluation of single-seed ablations with unfiltered mAP for Table 2.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parent.parent
CV_DIR = ROOT / "detection" if (ROOT / "detection").exists() else ROOT / "Computer Vision"
for p in (str(ROOT), str(CV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from eval_utils import compute_detection_metrics, patient_bootstrap_detection_ci
from train_faster_rcnn import (
    benchmark_inference_ms as benchmark_frcnn_ms,
    build_frcnn,
    predict_dataset as predict_frcnn,
    select_safe_device,
    train_one_config as train_frcnn_run,
)
from train_yolo import (
    DATA_YAML,
    benchmark_yolo_ms,
    get_yolo_device,
    predict_records_yolo,
)

ANNOTATIONS_JSON = CV_DIR / "dataset" / "annotations.json"
OUT_DIR = ROOT / "outputs" / "mdpi_revision"
FRCNN_RUNS_DIR = OUT_DIR / "runs_3seed" / "faster_rcnn"
YOLO_RUNS_DIR = OUT_DIR / "runs_3seed" / "yolo"

SEEDS = [0, 1, 42]
EPOCHS = 30
FRCNN_NMS_GRID = (0.3, 0.5, 0.7)
FRCNN_SCORE_GRID = (0.1, 0.25, 0.5, 0.7)
YOLO_IOU_GRID = (0.3, 0.5, 0.7)
YOLO_CONF_GRID = (0.1, 0.25, 0.5, 0.7)


def _save_state(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_frcnn_seed(seed: int, train_recs: list[dict], val_recs: list[dict], test_recs: list[dict], device: torch.device) -> dict:
    run_name = f"frcnn_aug_t3_ep{EPOCHS}_seed{seed}"
    run_dir = FRCNN_RUNS_DIR / run_name
    ckpt_path = run_dir / "best.pt"
    hist_path = run_dir / "history.json"

    # Train (monkeypatching RUNS_DIR in train_faster_rcnn module cleanly)
    import train_faster_rcnn as tfr

    tfr.RUNS_DIR = FRCNN_RUNS_DIR
    if ckpt_path.exists() and hist_path.exists():
        print(f"[Resume] Found existing {run_name} checkpoint, skipping training.")
        history = json.loads(hist_path.read_text(encoding="utf-8"))
        best_ep_rec = max(history, key=lambda r: r["val_map_50_95"])
        train_res = {
            "name": run_name,
            "trainable_backbone_layers": 3,
            "augment": True,
            "epochs": EPOCHS,
            "seed": seed,
            "best_epoch": best_ep_rec["epoch"],
            "best_val_map_50": best_ep_rec["val_map_50"],
            "best_val_map_50_95": best_ep_rec["val_map_50_95"],
            "train_time_min": round(sum(h["epoch_sec"] for h in history) / 60.0, 2),
            "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
            "checkpoint": str(ckpt_path),
            "history": history,
        }
    else:
        train_res = train_frcnn_run(
            name=run_name,
            train_recs=train_recs,
            val_recs=val_recs,
            device=device,
            trainable_backbone_layers=3,
            augment=True,
            epochs=EPOCHS,
            batch_size=4,
            lr=0.005,
            seed=seed,
        )
        train_res["seed"] = seed

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_frcnn(trainable_backbone_layers=3, box_nms_thresh=0.5)
    model.load_state_dict(ckpt["state_dict"])
    model.roi_heads.score_thresh = 0.001  # keep full raw score tail for unfiltered mAP & sweeps
    model.to(device)

    # Joint NMS x score threshold sweep on val maximizing val F1
    val_grid = []
    for nms_thr in FRCNN_NMS_GRID:
        model.roi_heads.nms_thresh = nms_thr
        vp, vt = predict_frcnn(model, val_recs, device, batch_size=4)
        for s_thr in FRCNN_SCORE_GRID:
            m = compute_detection_metrics(vp, vt, score_thresh=s_thr, iou_thresh=0.5)
            val_grid.append({"box_nms_thresh": nms_thr, "score_thresh": s_thr, **m})

    best_val_cfg = max(
        val_grid,
        key=lambda x: (x["f1"], x["map_50_95"], x["score_thresh"] == 0.5 and x["box_nms_thresh"] == 0.5),
    )
    sel_nms = best_val_cfg["box_nms_thresh"]
    sel_score = best_val_cfg["score_thresh"]

    # Single test evaluation at val-selected (nms, score)
    model.roi_heads.nms_thresh = sel_nms
    test_preds, test_tgts = predict_frcnn(model, test_recs, device, batch_size=4)
    test_metrics = compute_detection_metrics(test_preds, test_tgts, score_thresh=sel_score, iou_thresh=0.5)
    test_pids = [r["patient_id"] for r in test_recs]
    test_ci = patient_bootstrap_detection_ci(
        test_preds, test_tgts, test_pids, score_thresh=sel_score, iou_thresh=0.5, n_boot=500, seed=42
    )
    inf_ms = benchmark_frcnn_ms(model, test_recs, device)

    pred_path = run_dir / "test_preds.json"
    pred_records = [
        {
            "name": r["name"],
            "patient_id": r["patient_id"],
            "gt_boxes": r["boxes"],
            "gt_labels": r["labels"],
            "pred_boxes": p["boxes"],
            "pred_labels": p["labels"],
            "pred_scores": p["scores"],
        }
        for r, p in zip(test_recs, test_preds)
    ]
    pred_path.write_text(json.dumps(pred_records, indent=2), encoding="utf-8")

    print(
        f"[TEST FRCNN seed={seed}] nms={sel_nms} score={sel_score} | "
        f"mAP@0.5={test_metrics['map_50']:.4f} mAP@0.5:0.95={test_metrics['map_50_95']:.4f} "
        f"P={test_metrics['precision']:.4f} R={test_metrics['recall']:.4f} F1={test_metrics['f1']:.4f} "
        f"inf={inf_ms:.2f} ms"
    )
    return {
        "seed": seed,
        "run_name": run_name,
        "train_time_min": train_res["train_time_min"],
        "model_size_mb": train_res["model_size_mb"],
        "best_epoch": train_res["best_epoch"],
        "selected_nms_thresh": sel_nms,
        "selected_score_thresh": sel_score,
        "val_best_f1": best_val_cfg["f1"],
        "val_best_map_50": best_val_cfg["map_50"],
        "val_best_map_50_95": best_val_cfg["map_50_95"],
        "val_grid": val_grid,
        "test_metrics": test_metrics,
        "test_patient_ci95": test_ci,
        "inference_ms_per_img": inf_ms,
        "checkpoint": str(ckpt_path),
        "test_preds_path": str(pred_path),
    }


def run_yolo_seed(seed: int, val_recs: list[dict], test_recs: list[dict], device: str) -> dict:
    run_name = f"yolov8s_640_ep{EPOCHS}_seed{seed}"
    run_dir = YOLO_RUNS_DIR / run_name
    best_pt = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"

    if best_pt.exists() and results_csv.exists():
        print(f"[Resume] Found existing {run_name}, skipping training.")
        train_min = 0.0
    else:
        YOLO_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        base_pt = ROOT / "yolov8s.pt"
        model = YOLO(str(base_pt if base_pt.exists() else "yolov8s.pt"))
        t0 = time.perf_counter()
        model.train(
            data=str(DATA_YAML),
            epochs=EPOCHS,
            imgsz=640,
            batch=16,
            seed=seed,
            device=device,
            workers=0,
            project=str(YOLO_RUNS_DIR),
            name=run_name,
            exist_ok=True,
            verbose=False,
            plots=True,
        )
        train_min = round((time.perf_counter() - t0) / 60.0, 2)

    size_mb = round(best_pt.stat().st_size / (1024 * 1024), 2)
    best_model = YOLO(str(best_pt))

    # Joint IoU x conf sweep on val maximizing val F1
    val_grid = []
    for iou_thr in YOLO_IOU_GRID:
        vp, vt = predict_records_yolo(best_model, val_recs, imgsz=640, conf=0.001, iou=iou_thr, device=device)
        for conf_thr in YOLO_CONF_GRID:
            m = compute_detection_metrics(vp, vt, score_thresh=conf_thr, iou_thresh=0.5)
            val_grid.append({"iou": iou_thr, "conf": conf_thr, **m})

    best_val_cfg = max(
        val_grid,
        key=lambda x: (x["f1"], x["map_50_95"], x["conf"] == 0.25 and x["iou"] == 0.5),
    )
    sel_iou = best_val_cfg["iou"]
    sel_conf = best_val_cfg["conf"]

    # Native Ultralytics test evaluation + unified test evaluation
    native_test = best_model.val(
        data=str(DATA_YAML), split="test", imgsz=640, conf=0.001, iou=sel_iou, device=device, workers=0, verbose=False
    )
    test_preds, test_tgts = predict_records_yolo(best_model, test_recs, imgsz=640, conf=0.001, iou=sel_iou, device=device)
    test_metrics = compute_detection_metrics(test_preds, test_tgts, score_thresh=sel_conf, iou_thresh=0.5)
    test_pids = [r["patient_id"] for r in test_recs]
    test_ci = patient_bootstrap_detection_ci(
        test_preds, test_tgts, test_pids, score_thresh=sel_conf, iou_thresh=0.5, n_boot=500, seed=42
    )
    inf_ms = benchmark_yolo_ms(best_model, test_recs, imgsz=640, conf=sel_conf, iou=sel_iou, device=device)

    pred_path = run_dir / "test_preds.json"
    pred_records = [
        {
            "name": r["name"],
            "patient_id": r["patient_id"],
            "gt_boxes": r["boxes"],
            "gt_labels": r["labels"],
            "pred_boxes": p["boxes"],
            "pred_labels": p["labels"],
            "pred_scores": p["scores"],
        }
        for r, p in zip(test_recs, test_preds)
    ]
    pred_path.write_text(json.dumps(pred_records, indent=2), encoding="utf-8")

    print(
        f"[TEST YOLOv8s seed={seed}] iou={sel_iou} conf={sel_conf} | "
        f"mAP@0.5={test_metrics['map_50']:.4f} mAP@0.5:0.95={test_metrics['map_50_95']:.4f} "
        f"P={test_metrics['precision']:.4f} R={test_metrics['recall']:.4f} F1={test_metrics['f1']:.4f} "
        f"inf={inf_ms:.2f} ms"
    )
    return {
        "seed": seed,
        "run_name": run_name,
        "train_time_min": train_min,
        "model_size_mb": size_mb,
        "selected_iou": sel_iou,
        "selected_conf": sel_conf,
        "val_best_f1": best_val_cfg["f1"],
        "val_best_map_50": best_val_cfg["map_50"],
        "val_best_map_50_95": best_val_cfg["map_50_95"],
        "val_grid": val_grid,
        "test_metrics": test_metrics,
        "native_test_map50": round(float(native_test.box.map50), 4),
        "native_test_map50_95": round(float(native_test.box.map), 4),
        "test_patient_ci95": test_ci,
        "inference_ms_per_img": inf_ms,
        "weights_path": str(best_pt),
        "test_preds_path": str(pred_path),
    }


def evaluate_existing_ablations(val_recs: list[dict], test_recs: list[dict], frcnn_dev: torch.device, yolo_dev: str) -> list[dict]:
    """Re-evaluate existing single-seed ablation checkpoints under unfiltered mAP & val-F1 selection."""
    rows = []
    yolo_ablations = [
        ("yolov8n_640_scratch", 640, 50, "Scratch, 640x640"),
        ("yolov8n_416_pretrained", 416, 50, "COCO, 416x416"),
        ("yolov8n_640_pretrained", 640, 50, "COCO, 640x640"),
        ("yolov8n_960_pretrained", 960, 50, "COCO, 960x960"),
        ("yolov8s_640_pretrained", 640, 50, "COCO, 640x640"),
    ]
    old_yolo = {r["name"]: r for r in json.loads((CV_DIR / "results" / "yolo_results.json").read_text())["runs"]}
    for rname, imgsz, epochs, desc in yolo_ablations:
        best_pt = CV_DIR / "runs" / "detect" / rname / "weights" / "best.pt"
        if not best_pt.exists():
            continue
        m = YOLO(str(best_pt))
        vp, vt = predict_records_yolo(m, val_recs, imgsz=imgsz, conf=0.001, iou=0.5, device=yolo_dev)
        best_v = max(
            [{"conf": c, **compute_detection_metrics(vp, vt, score_thresh=c, iou_thresh=0.5)} for c in (0.1, 0.25, 0.5)],
            key=lambda x: x["f1"],
        )
        rows.append(
            {
                "model": rname,
                "config": desc,
                "epochs": epochs,
                "train_time_min": old_yolo[rname]["train_time_min"],
                "size_mb": old_yolo[rname]["model_size_mb"],
                "val_map_50": best_v["map_50"],
                "val_map_50_95": best_v["map_50_95"],
                "val_precision": best_v["precision"],
                "val_recall": best_v["recall"],
                "val_f1": best_v["f1"],
                "val_thr": f"iou=0.5,conf={best_v['conf']}",
            }
        )

    old_frcnn = {r["name"]: r for r in json.loads((CV_DIR / "results" / "frcnn_results.json").read_text())["runs"]}
    for rname, t_layers, desc in [
        ("frcnn_frozen_t1_noaug", 1, "COCO, 512x512, t=1, no aug"),
        ("frcnn_base_t3_noaug", 3, "COCO, 512x512, t=3, no aug"),
        ("frcnn_aug_t3", 3, "COCO, 512x512, t=3, flip+jitter"),
    ]:
        ckpt_p = CV_DIR / "runs" / "faster_rcnn" / rname / "best.pt"
        if not ckpt_p.exists():
            continue
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model = build_frcnn(trainable_backbone_layers=t_layers, box_nms_thresh=0.5)
        model.load_state_dict(ckpt["state_dict"])
        model.roi_heads.score_thresh = 0.001
        model.to(frcnn_dev)
        vp, vt = predict_frcnn(model, val_recs, frcnn_dev, batch_size=4)
        best_v = max(
            [{"score": s, **compute_detection_metrics(vp, vt, score_thresh=s, iou_thresh=0.5)} for s in (0.1, 0.25, 0.5, 0.7)],
            key=lambda x: x["f1"],
        )
        rows.append(
            {
                "model": rname,
                "config": desc,
                "epochs": 10,
                "train_time_min": old_frcnn[rname]["train_time_min"],
                "size_mb": old_frcnn[rname]["model_size_mb"],
                "val_map_50": best_v["map_50"],
                "val_map_50_95": best_v["map_50_95"],
                "val_precision": best_v["precision"],
                "val_recall": best_v["recall"],
                "val_f1": best_v["f1"],
                "val_thr": f"nms=0.5,score={best_v['score']}",
            }
        )
    return rows


def summarize_3seed(seed_runs: list[dict], label: str) -> dict:
    def _ms(arr: list[float]) -> str:
        return f"{np.mean(arr):.4f} ± {np.std(arr, ddof=1):.4f}"

    m50 = [r["test_metrics"]["map_50"] for r in seed_runs]
    m95 = [r["test_metrics"]["map_50_95"] for r in seed_runs]
    pr = [r["test_metrics"]["precision"] for r in seed_runs]
    rc = [r["test_metrics"]["recall"] for r in seed_runs]
    f1 = [r["test_metrics"]["f1"] for r in seed_runs]
    d50 = [r["test_metrics"]["per_class_map_50"]["1"] if "1" in r["test_metrics"]["per_class_map_50"] else r["test_metrics"]["per_class_map_50"][1] for r in seed_runs]
    d95 = [r["test_metrics"]["per_class_map_50_95"]["1"] if "1" in r["test_metrics"]["per_class_map_50_95"] else r["test_metrics"]["per_class_map_50_95"][1] for r in seed_runs]
    c50 = [r["test_metrics"]["per_class_map_50"]["2"] if "2" in r["test_metrics"]["per_class_map_50"] else r["test_metrics"]["per_class_map_50"][2] for r in seed_runs]
    c95 = [r["test_metrics"]["per_class_map_50_95"]["2"] if "2" in r["test_metrics"]["per_class_map_50_95"] else r["test_metrics"]["per_class_map_50_95"][2] for r in seed_runs]
    inf = [r["inference_ms_per_img"] for r in seed_runs]
    best_r = max(seed_runs, key=lambda r: r["val_best_f1"])
    return {
        "model": label,
        "epochs": EPOCHS,
        "seeds": ",".join(str(r["seed"]) for r in seed_runs),
        "map_50_mean_std": _ms(m50),
        "map_50_95_mean_std": _ms(m95),
        "precision_mean_std": _ms(pr),
        "recall_mean_std": _ms(rc),
        "f1_mean_std": _ms(f1),
        "disc_ap50_mean_std": _ms(d50),
        "disc_ap50_95_mean_std": _ms(d95),
        "cup_ap50_mean_std": _ms(c50),
        "cup_ap50_95_mean_std": _ms(c95),
        "inference_ms_mean_std": f"{np.mean(inf):.2f} ± {np.std(inf, ddof=1):.2f}",
        "model_size_mb": seed_runs[0]["model_size_mb"],
        "best_seed": best_r["seed"],
        "best_seed_map50_ci95": str(best_r["test_patient_ci95"]["map_50"]),
        "best_seed_map50_95_ci95": str(best_r["test_patient_ci95"]["map_50_95"]),
        "best_seed_f1_ci95": str(best_r["test_patient_ci95"]["f1"]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(ANNOTATIONS_JSON.read_text(encoding="utf-8"))
    train_recs = [a for a in annotations if a["split"] == "train"]
    val_recs = [a for a in annotations if a["split"] == "val"]
    test_recs = [a for a in annotations if a["split"] == "test"]
    print(f"PAPILA split: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")

    frcnn_dev = select_safe_device(train_recs)
    yolo_dev = get_yolo_device()
    print(f"Devices -> Faster R-CNN: {frcnn_dev} | YOLOv8s: {yolo_dev}")

    state_path = OUT_DIR / "detector_3seed_results.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state.setdefault("epochs", EPOCHS)
    state.setdefault("seeds", SEEDS)
    state.setdefault("yolo_seeds", {})
    state.setdefault("frcnn_seeds", {})

    if "ablations_unfiltered" not in state:
        print("\n=== Re-evaluating existing ablations with unfiltered mAP ===")
        state["ablations_unfiltered"] = evaluate_existing_ablations(val_recs, test_recs, frcnn_dev, yolo_dev)
        _save_state(state, state_path)
        pd.DataFrame(state["ablations_unfiltered"]).to_csv(OUT_DIR / "table2_ablations_unfiltered.csv", index=False)

    for seed in SEEDS:
        skey = str(seed)
        if skey not in state["yolo_seeds"]:
            print(f"\n=== Training & evaluating YOLOv8s (epochs={EPOCHS}, seed={seed}) ===")
            state["yolo_seeds"][skey] = run_yolo_seed(seed, val_recs, test_recs, yolo_dev)
            _save_state(state, state_path)

    for seed in SEEDS:
        skey = str(seed)
        if skey not in state["frcnn_seeds"]:
            print(f"\n=== Training & evaluating Faster R-CNN (epochs={EPOCHS}, seed={seed}) ===")
            state["frcnn_seeds"][skey] = run_frcnn_seed(seed, train_recs, val_recs, test_recs, frcnn_dev)
            _save_state(state, state_path)

    yolo_list = [state["yolo_seeds"][str(s)] for s in SEEDS]
    frcnn_list = [state["frcnn_seeds"][str(s)] for s in SEEDS]
    summary_rows = [
        summarize_3seed(frcnn_list, "Faster R-CNN (ResNet50-FPN, 30 ep)"),
        summarize_3seed(yolo_list, "YOLOv8s (640px, 30 ep)"),
    ]
    state["summary_3seed"] = summary_rows
    _save_state(state, state_path)
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "table3_detectors_3seed.csv", index=False)
    print("\n=== 3-Seed Equalized Summary ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
