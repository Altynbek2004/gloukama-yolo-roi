"""Part 2: YOLOv8 (Ultralytics) training, evaluation, and ablation experiments."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from eval_utils import compute_detection_metrics

CV_DIR = Path(__file__).resolve().parent
DATA_YAML = CV_DIR / "dataset" / "data.yaml"
ANNOTATIONS_JSON = CV_DIR / "dataset" / "annotations.json"
RUNS_DIR = CV_DIR / "runs" / "detect"
RESULTS_DIR = CV_DIR / "results"


def get_yolo_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def predict_records_yolo(
    model: YOLO,
    records: list[dict],
    imgsz: int,
    conf: float = 0.001,
    iou: float = 0.7,
    device: str = "mps",
) -> tuple[list[dict], list[dict]]:
    preds, targets = [], []
    for rec in records:
        res = model.predict(
            source=rec["image_path"],
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
        )[0]
        boxes = res.boxes.xyxy.detach().cpu().numpy().tolist() if len(res.boxes) else []
        scores = res.boxes.conf.detach().cpu().numpy().tolist() if len(res.boxes) else []
        # Map YOLO class {0, 1} -> unified class {1, 2}
        labels = [int(c) + 1 for c in res.boxes.cls.detach().cpu().numpy().tolist()] if len(res.boxes) else []
        preds.append({"boxes": boxes, "scores": scores, "labels": labels})
        targets.append({"boxes": rec["boxes"], "labels": rec["labels"]})
    return preds, targets


def benchmark_yolo_ms(model: YOLO, records: list[dict], imgsz: int, conf: float, iou: float, device: str) -> float:
    for i in range(min(5, len(records))):
        _ = model.predict(source=records[i]["image_path"], imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for rec in records:
        _ = model.predict(source=rec["image_path"], imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    if device == "mps":
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / len(records), 2)


def train_yolo_run(
    run_name: str,
    model_spec: str,
    imgsz: int,
    batch: int,
    epochs: int,
    device: str,
    val_recs: list[dict],
    seed: int = 0,
) -> dict:
    model = YOLO(model_spec)
    t0 = time.perf_counter()
    model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
        workers=0,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        verbose=False,
        plots=True,
    )
    train_min = round((time.perf_counter() - t0) / 60.0, 2)

    save_dir = RUNS_DIR / run_name
    best_pt = save_dir / "weights" / "best.pt"
    size_mb = round(best_pt.stat().st_size / (1024 * 1024), 2)

    best_model = YOLO(str(best_pt))
    val_preds, val_tgts = predict_records_yolo(best_model, val_recs, imgsz=imgsz, conf=0.001, iou=0.7, device=device)
    val_metrics_unified = compute_detection_metrics(val_preds, val_tgts, score_thresh=0.25, iou_thresh=0.5)

    results_csv = save_dir / "results.csv"
    df_res = pd.read_csv(results_csv)
    df_res.columns = [c.strip() for c in df_res.columns]

    return {
        "name": run_name,
        "model_spec": model_spec,
        "pretrained": model_spec.endswith(".pt"),
        "imgsz": imgsz,
        "batch": batch,
        "epochs": epochs,
        "train_time_min": train_min,
        "model_size_mb": size_mb,
        "weights_path": str(best_pt),
        "results_csv": str(results_csv),
        "confusion_matrix_path": str(save_dir / "confusion_matrix.png"),
        "val_map_50_unified": val_metrics_unified["map_50"],
        "val_map_50_95_unified": val_metrics_unified["map_50_95"],
        "val_precision_unified": val_metrics_unified["precision"],
        "val_recall_unified": val_metrics_unified["recall"],
        "final_val_map50_native": round(float(df_res["metrics/mAP50(B)"].max()), 4),
        "final_val_map50_95_native": round(float(df_res["metrics/mAP50-95(B)"].max()), 4),
    }


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    annotations = json.loads(ANNOTATIONS_JSON.read_text(encoding="utf-8"))
    val_recs = [a for a in annotations if a["split"] == "val"]
    test_recs = [a for a in annotations if a["split"] == "test"]
    device = get_yolo_device()
    print(f"YOLO device: {device} | val={len(val_recs)} | test={len(test_recs)}")

    # Baseline + 3 training ablations (model size, image size 416/960, scratch vs pretrained)
    experiments = [
        ("yolov8n_640_pretrained", "yolov8n.pt", 640, 16, 50),
        ("yolov8s_640_pretrained", "yolov8s.pt", 640, 16, 50),
        ("yolov8n_416_pretrained", "yolov8n.pt", 416, 16, 50),
        ("yolov8n_960_pretrained", "yolov8n.pt", 960, 8, 50),
        ("yolov8n_640_scratch", "yolov8n.yaml", 640, 16, 50),
    ]

    runs = []
    for run_name, model_spec, imgsz, batch, epochs in experiments:
        print(f"\n--- Running {run_name} ({model_spec}, imgsz={imgsz}, batch={batch}, epochs={epochs}) ---")
        res = train_yolo_run(
            run_name=run_name,
            model_spec=model_spec,
            imgsz=imgsz,
            batch=batch,
            epochs=epochs,
            device=device,
            val_recs=val_recs,
            seed=0,
        )
        runs.append(res)
        print(
            f"[{run_name}] time={res['train_time_min']:.2f}m size={res['model_size_mb']:.2f}MB | "
            f"val mAP@0.5={res['val_map_50_unified']:.4f} mAP@0.5:0.95={res['val_map_50_95_unified']:.4f}"
        )

    best_run = max(runs, key=lambda r: r["val_map_50_95_unified"])
    print(f"\nBest YOLO run on val: {best_run['name']} (mAP@0.5:0.95={best_run['val_map_50_95_unified']:.4f})")

    best_model = YOLO(best_run["weights_path"])

    # Exp 4: Inference threshold sweep (conf x iou) on val split
    threshold_sweep = []
    for iou_thr in (0.5, 0.7):
        vp_raw, vt = predict_records_yolo(best_model, val_recs, imgsz=best_run["imgsz"], conf=0.001, iou=iou_thr, device=device)
        for conf_thr in (0.1, 0.25, 0.5):
            m = compute_detection_metrics(vp_raw, vt, score_thresh=conf_thr, iou_thresh=0.5)
            threshold_sweep.append({"conf": conf_thr, "iou": iou_thr, **m})
            print(f"  Val conf={conf_thr} iou={iou_thr}: mAP@0.5={m['map_50']:.4f} mAP@0.5:0.95={m['map_50_95']:.4f} P={m['precision']:.4f} R={m['recall']:.4f}")

    best_thr_entry = max(threshold_sweep, key=lambda x: (x["f1"], x["conf"] == 0.25 and x["iou"] == 0.7))
    sel_conf = best_thr_entry["conf"]
    sel_iou = best_thr_entry["iou"]

    # Native Ultralytics test evaluation on best run AND baseline run
    native_test_metrics = best_model.val(data=str(DATA_YAML), split="test", imgsz=best_run["imgsz"], conf=0.001, iou=sel_iou, device=device, workers=0, verbose=False)
    baseline_run = next(r for r in runs if r["name"] == "yolov8n_640_pretrained")
    base_model = YOLO(baseline_run["weights_path"])
    base_test_preds, base_test_tgts = predict_records_yolo(base_model, test_recs, imgsz=640, conf=0.001, iou=0.7, device=device)
    base_test_metrics = compute_detection_metrics(base_test_preds, base_test_tgts, score_thresh=0.25, iou_thresh=0.5)
    base_inf_ms = benchmark_yolo_ms(base_model, test_recs, imgsz=640, conf=0.25, iou=0.7, device=device)

    # Unified test evaluation on best run
    test_preds, test_tgts = predict_records_yolo(best_model, test_recs, imgsz=best_run["imgsz"], conf=0.001, iou=sel_iou, device=device)
    test_metrics = compute_detection_metrics(test_preds, test_tgts, score_thresh=sel_conf, iou_thresh=0.5)
    test_metrics_default = compute_detection_metrics(test_preds, test_tgts, score_thresh=0.25, iou_thresh=0.5)
    inf_ms = benchmark_yolo_ms(best_model, test_recs, imgsz=best_run["imgsz"], conf=sel_conf, iou=sel_iou, device=device)

    print(
        f"\n[TEST] Best YOLO ({best_run['name']} @ conf={sel_conf}, iou={sel_iou}): "
        f"mAP@0.5={test_metrics['map_50']:.4f}, mAP@0.5:0.95={test_metrics['map_50_95']:.4f}, "
        f"P={test_metrics['precision']:.4f}, R={test_metrics['recall']:.4f}, inf={inf_ms:.2f} ms/img"
    )
    print(
        f"[TEST] Native Ultralytics val(split='test'): map50={float(native_test_metrics.box.map50):.4f}, "
        f"map={float(native_test_metrics.box.map):.4f}"
    )

    summary = {
        "device": device,
        "runs": runs,
        "best_run_name": best_run["name"],
        "threshold_sweep_val": threshold_sweep,
        "selected_conf": sel_conf,
        "selected_iou": sel_iou,
        "test_metrics": test_metrics,
        "test_metrics_at_025": test_metrics_default,
        "native_test_map50": round(float(native_test_metrics.box.map50), 4),
        "native_test_map50_95": round(float(native_test_metrics.box.map), 4),
        "inference_ms_per_img": inf_ms,
        "train_time_min": best_run["train_time_min"],
        "model_size_mb": best_run["model_size_mb"],
        "baseline_test_metrics": base_test_metrics,
        "baseline_inference_ms": base_inf_ms,
    }
    (RESULTS_DIR / "yolo_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    test_pred_records = []
    for rec, pred in zip(test_recs, test_preds):
        test_pred_records.append(
            {
                "name": rec["name"],
                "patient_id": rec["patient_id"],
                "eye": rec["eye"],
                "types": rec["types"],
                "image_path": rec["image_path"],
                "gt_boxes": rec["boxes"],
                "gt_labels": rec["labels"],
                "pred_boxes": pred["boxes"],
                "pred_labels": pred["labels"],
                "pred_scores": pred["scores"],
            }
        )
    (RESULTS_DIR / "yolo_test_preds.json").write_text(json.dumps(test_pred_records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
