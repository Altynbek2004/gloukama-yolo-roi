"""Part 1: Faster R-CNN (ResNet50-FPN) training, evaluation, and ablation experiments."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from eval_utils import compute_detection_metrics

CV_DIR = Path(__file__).resolve().parent
ANNOTATIONS_JSON = CV_DIR / "dataset" / "annotations.json"
RUNS_DIR = CV_DIR / "runs" / "faster_rcnn"
RESULTS_DIR = CV_DIR / "results"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FundusDetectionDataset(Dataset):
    """Torchvision detection dataset returning (image_tensor, target_dict)."""

    def __init__(self, records: list[dict], augment: bool = False) -> None:
        self.records = records
        self.augment = augment
        self.jitter = ColorJitter(brightness=0.2, contrast=0.2)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_bgr = cv2.imread(rec["image_path"])
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        w, h = pil_img.size

        boxes = np.asarray(rec["boxes"], dtype=np.float32).copy()
        labels = np.asarray(rec["labels"], dtype=np.int64).copy()

        if self.augment:
            if random.random() < 0.5:
                pil_img = TF.hflip(pil_img)
                old_x1 = boxes[:, 0].copy()
                old_x2 = boxes[:, 2].copy()
                boxes[:, 0] = w - old_x2
                boxes[:, 2] = w - old_x1
            pil_img = self.jitter(pil_img)

        img_tensor = TF.to_tensor(pil_img)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_frcnn(trainable_backbone_layers: int = 3, box_nms_thresh: float = 0.5):
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=512,
        max_size=512,
        box_nms_thresh=box_nms_thresh,
    )
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes=3)
    return model


def select_safe_device(sample_records: list[dict]) -> torch.device:
    if not torch.backends.mps.is_available():
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps")
    try:
        ds = FundusDetectionDataset(sample_records[:2], augment=False)
        dl = DataLoader(ds, batch_size=2, collate_fn=collate_fn)
        model = build_frcnn(trainable_backbone_layers=3).to(device)
        model.train()
        images, targets = next(iter(dl))
        images = [i.to(device) for i in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss on MPS: {loss.item()}")
        loss.backward()
        model.eval()
        with torch.no_grad():
            _ = model(images[:1])
        torch.mps.empty_cache()
        print("MPS safety check passed (train + backward + eval).")
        return device
    except Exception as exc:
        print(f"MPS safety check failed ({exc}); falling back to CPU.")
        return torch.device("cpu")


@torch.no_grad()
def predict_dataset(model, records: list[dict], device: torch.device, batch_size: int = 4) -> tuple[list[dict], list[dict]]:
    ds = FundusDetectionDataset(records, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    model.eval()
    preds, targets = [], []
    for images, tgts in dl:
        images_dev = [i.to(device) for i in images]
        outputs = model(images_dev)
        for out, tgt in zip(outputs, tgts):
            preds.append(
                {
                    "boxes": out["boxes"].detach().cpu().numpy().tolist(),
                    "labels": out["labels"].detach().cpu().numpy().tolist(),
                    "scores": out["scores"].detach().cpu().numpy().tolist(),
                }
            )
            targets.append(
                {
                    "boxes": tgt["boxes"].numpy().tolist(),
                    "labels": tgt["labels"].numpy().tolist(),
                }
            )
    return preds, targets


@torch.no_grad()
def benchmark_inference_ms(model, records: list[dict], device: torch.device) -> float:
    ds = FundusDetectionDataset(records, augment=False)
    model.eval()
    # Warmup
    for i in range(min(5, len(ds))):
        img, _ = ds[i]
        _ = model([img.to(device)])
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for i in range(len(ds)):
        img, _ = ds[i]
        _ = model([img.to(device)])
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / len(ds), 2)


def train_one_config(
    name: str,
    train_recs: list[dict],
    val_recs: list[dict],
    device: torch.device,
    trainable_backbone_layers: int = 3,
    augment: bool = False,
    epochs: int = 15,
    batch_size: int = 4,
    lr: float = 0.005,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = FundusDetectionDataset(train_recs, augment=augment)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)

    model = build_frcnn(trainable_backbone_layers=trainable_backbone_layers, box_nms_thresh=0.5).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)

    # 1-epoch linear warmup + cosine annealing to avoid RPN divergence at batch=4
    warmup_iters = max(1, len(train_loader) - 1)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warmup_iters)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - 1), eta_min=1e-5)

    history = []
    best_map = -1.0
    best_ckpt = run_dir / "best.pt"
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sums = {"total": 0.0, "loss_classifier": 0.0, "loss_box_reg": 0.0, "loss_objectness": 0.0, "loss_rpn_box_reg": 0.0}
        n_batches = 0

        for images, targets in train_loader:
            images = [i.to(device) for i in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{name}] Non-finite loss at epoch {ep}: {loss_dict}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            opt.step()
            if ep == 1:
                warmup.step()

            loss_sums["total"] += float(loss.item())
            for k in ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"):
                loss_sums[k] += float(loss_dict[k].item())
            n_batches += 1

        if ep > 1:
            cosine.step()

        preds, tgts = predict_dataset(model, val_recs, device, batch_size=batch_size)
        val_metrics = compute_detection_metrics(preds, tgts, score_thresh=0.5, iou_thresh=0.5)
        ep_sec = time.perf_counter() - ep_t0

        rec = {
            "epoch": ep,
            "train_loss": round(loss_sums["total"] / n_batches, 4),
            "loss_classifier": round(loss_sums["loss_classifier"] / n_batches, 4),
            "loss_box_reg": round(loss_sums["loss_box_reg"] / n_batches, 4),
            "loss_objectness": round(loss_sums["loss_objectness"] / n_batches, 4),
            "loss_rpn_box_reg": round(loss_sums["loss_rpn_box_reg"] / n_batches, 4),
            "val_map_50": val_metrics["map_50"],
            "val_map_50_95": val_metrics["map_50_95"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(rec)
        print(
            f"[{name}] ep {ep:02d}/{epochs} | loss={rec['train_loss']:.4f} | "
            f"val mAP@0.5={rec['val_map_50']:.4f} mAP@0.5:0.95={rec['val_map_50_95']:.4f} "
            f"P={rec['val_precision']:.3f} R={rec['val_recall']:.3f} ({ep_sec:.1f}s)"
        )
        if val_metrics["map_50_95"] > best_map:
            best_map = val_metrics["map_50_95"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": ep,
                    "trainable_backbone_layers": trainable_backbone_layers,
                    "augment": augment,
                    "val_metrics": val_metrics,
                },
                best_ckpt,
            )

    train_min = round((time.perf_counter() - t_start) / 60.0, 2)
    size_mb = round(best_ckpt.stat().st_size / (1024 * 1024), 2)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    best_ep_rec = max(history, key=lambda r: r["val_map_50_95"])
    return {
        "name": name,
        "trainable_backbone_layers": trainable_backbone_layers,
        "augment": augment,
        "epochs": epochs,
        "best_epoch": best_ep_rec["epoch"],
        "best_val_map_50": best_ep_rec["val_map_50"],
        "best_val_map_50_95": best_ep_rec["val_map_50_95"],
        "best_val_precision": best_ep_rec["val_precision"],
        "best_val_recall": best_ep_rec["val_recall"],
        "train_time_min": train_min,
        "model_size_mb": size_mb,
        "checkpoint": str(best_ckpt),
        "history": history,
    }


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    annotations = json.loads(ANNOTATIONS_JSON.read_text(encoding="utf-8"))
    train_recs = [a for a in annotations if a["split"] == "train"]
    val_recs = [a for a in annotations if a["split"] == "val"]
    test_recs = [a for a in annotations if a["split"] == "test"]
    print(f"Loaded splits: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")

    device = select_safe_device(train_recs)
    print(f"Using device: {device}")

    configs = [
        ("frcnn_base_t3_noaug", 3, False),
        ("frcnn_frozen_t1_noaug", 1, False),
        ("frcnn_aug_t3", 3, True),
    ]
    runs = []
    for cfg_name, t_layers, aug in configs:
        res = train_one_config(
            name=cfg_name,
            train_recs=train_recs,
            val_recs=val_recs,
            device=device,
            trainable_backbone_layers=t_layers,
            augment=aug,
            epochs=10,
            batch_size=4,
            lr=0.005,
            seed=42,
        )
        runs.append(res)

    best_run = max(runs, key=lambda r: r["best_val_map_50_95"])
    print(f"\nBest Faster R-CNN run on val: {best_run['name']} (mAP@0.5:0.95={best_run['best_val_map_50_95']:.4f})")

    # Load best checkpoint for val threshold sweeps & final test evaluation
    ckpt = torch.load(best_run["checkpoint"], map_location="cpu", weights_only=False)
    best_model = build_frcnn(trainable_backbone_layers=best_run["trainable_backbone_layers"], box_nms_thresh=0.5)
    best_model.load_state_dict(ckpt["state_dict"])
    best_model.to(device)

    # Exp 3: Score threshold sweep on val (box_nms_thresh=0.5)
    val_preds_nms05, val_tgts = predict_dataset(best_model, val_recs, device)
    score_sweep = []
    for s_thr in (0.3, 0.5, 0.7):
        m = compute_detection_metrics(val_preds_nms05, val_tgts, score_thresh=s_thr, iou_thresh=0.5)
        score_sweep.append({"score_thresh": s_thr, **m})
        print(f"  Val score_thresh={s_thr}: mAP@0.5={m['map_50']:.4f} mAP@0.5:0.95={m['map_50_95']:.4f} P={m['precision']:.4f} R={m['recall']:.4f}")

    # Exp 4: NMS threshold sweep on val (score_thresh=0.5)
    nms_sweep = []
    for nms_thr in (0.3, 0.5, 0.7):
        best_model.roi_heads.nms_thresh = nms_thr
        vp, vt = predict_dataset(best_model, val_recs, device)
        m = compute_detection_metrics(vp, vt, score_thresh=0.5, iou_thresh=0.5)
        nms_sweep.append({"box_nms_thresh": nms_thr, **m})
        print(f"  Val box_nms_thresh={nms_thr}: mAP@0.5={m['map_50']:.4f} mAP@0.5:0.95={m['map_50_95']:.4f} P={m['precision']:.4f} R={m['recall']:.4f}")

    # Select best score_thresh on val by F1 (defaulting to 0.5 on tie)
    best_score_entry = max(score_sweep, key=lambda x: (x["f1"], x["score_thresh"] == 0.5))
    selected_score = best_score_entry["score_thresh"]
    best_nms_entry = max(nms_sweep, key=lambda x: (x["map_50_95"], x["box_nms_thresh"] == 0.5))
    selected_nms = best_nms_entry["box_nms_thresh"]

    # Final evaluation on test set with selected NMS & score threshold (plus fixed 0.5 for clarity)
    best_model.roi_heads.nms_thresh = selected_nms
    test_preds, test_tgts = predict_dataset(best_model, test_recs, device)
    test_metrics = compute_detection_metrics(test_preds, test_tgts, score_thresh=selected_score, iou_thresh=0.5)
    test_metrics_05 = compute_detection_metrics(test_preds, test_tgts, score_thresh=0.5, iou_thresh=0.5)
    inf_ms = benchmark_inference_ms(best_model, test_recs, device)

    print(
        f"\n[TEST] Faster R-CNN ({best_run['name']} @ score={selected_score}, nms={selected_nms}): "
        f"mAP@0.5={test_metrics['map_50']:.4f}, mAP@0.5:0.95={test_metrics['map_50_95']:.4f}, "
        f"P={test_metrics['precision']:.4f}, R={test_metrics['recall']:.4f}, inf={inf_ms:.2f} ms/img"
    )

    summary = {
        "device": str(device),
        "runs": runs,
        "best_run_name": best_run["name"],
        "score_sweep_val": score_sweep,
        "nms_sweep_val": nms_sweep,
        "selected_score_thresh": selected_score,
        "selected_nms_thresh": selected_nms,
        "test_metrics": test_metrics,
        "test_metrics_at_05": test_metrics_05,
        "inference_ms_per_img": inf_ms,
        "train_time_min": best_run["train_time_min"],
        "model_size_mb": best_run["model_size_mb"],
    }
    (RESULTS_DIR / "frcnn_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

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
    (RESULTS_DIR / "frcnn_test_preds.json").write_text(json.dumps(test_pred_records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
