"""Lab 8 Part 1: U-Net (segmentation-models-pytorch) training and ablation experiments."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eval_seg_utils import evaluate_semantic_masks

LAB8_DIR = Path(__file__).resolve().parent
MANIFEST_JSON = LAB8_DIR / "dataset" / "manifest.json"
RUNS_DIR = LAB8_DIR / "runs" / "unet"
RESULTS_DIR = LAB8_DIR / "results"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FundusSegDataset(Dataset):
    """Returns (image [3, H, W] ImageNet-normalized, mask [2, H, W] binary float32)."""

    def __init__(self, records: list[dict], img_size: int = 512, augment: bool = False) -> None:
        self.records = records
        self.img_size = img_size
        self.augment = augment
        self.aug_tf = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img = cv2.cvtColor(cv2.imread(rec["image_path"]), cv2.COLOR_BGR2RGB)
        md = (cv2.imread(rec["disc_mask_path"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        mc = (cv2.imread(rec["cup_mask_path"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)

        if self.img_size != img.shape[0]:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            md = cv2.resize(md, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            mc = cv2.resize(mc, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        mask_hwc = np.stack([md, mc], axis=-1)
        if self.augment:
            out = self.aug_tf(image=img, mask=mask_hwc)
            img, mask_hwc = out["image"], out["mask"]

        img_f = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(mask_hwc.transpose(2, 0, 1).astype(np.float32))
        return img_t, mask_t


def load_native_gt_masks(records: list[dict]) -> list[np.ndarray]:
    gts = []
    for rec in records:
        md = cv2.imread(rec["disc_mask_path"], cv2.IMREAD_GRAYSCALE) > 127
        mc = cv2.imread(rec["cup_mask_path"], cv2.IMREAD_GRAYSCALE) > 127
        gts.append(np.stack([md, mc], axis=0))
    return gts


@torch.no_grad()
def predict_unet(
    model: nn.Module,
    records: list[dict],
    img_size: int,
    device: torch.device,
    batch_size: int = 8,
    threshold: float = 0.5,
) -> tuple[list[np.ndarray], np.ndarray]:
    ds = FundusSegDataset(records, img_size=img_size, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    bin_masks = []
    probs_list = []
    for imgs, _ in dl:
        logits = model(imgs.to(device))
        probs = torch.sigmoid(logits)
        if probs.shape[-1] != 512:
            probs = F.interpolate(probs, size=(512, 512), mode="bilinear", align_corners=False)
        probs_np = probs.detach().cpu().numpy()
        for p in probs_np:
            probs_list.append(p.astype(np.float16))
            bin_masks.append(p >= threshold)
    return bin_masks, np.stack(probs_list, axis=0)


@torch.no_grad()
def benchmark_unet_ms(model: nn.Module, records: list[dict], img_size: int, device: torch.device) -> float:
    ds = FundusSegDataset(records, img_size=img_size, augment=False)
    model.eval()
    for i in range(min(5, len(ds))):
        img, _ = ds[i]
        _ = model(img.unsqueeze(0).to(device))
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for i in range(len(ds)):
        img, _ = ds[i]
        _ = model(img.unsqueeze(0).to(device))
    if device.type == "mps":
        torch.mps.synchronize()
    return round(((time.perf_counter() - t0) * 1000.0) / len(ds), 2)


def train_one_unet(
    name: str,
    train_recs: list[dict],
    val_recs: list[dict],
    val_gt: list[np.ndarray],
    device: torch.device,
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    img_size: int = 512,
    loss_mode: str = "bce_dice",
    augment: bool = True,
    epochs: int = 30,
    batch_size: int = 8,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)

    tr_ds = FundusSegDataset(train_recs, img_size=img_size, augment=augment)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=2,
    ).to(device)

    bce = nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="multilabel", from_logits=True)

    opt = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": 1e-4},
            {"params": model.decoder.parameters(), "lr": 1e-3},
            {"params": model.segmentation_head.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    history = []
    best_dice = -1.0
    best_ckpt = run_dir / "best.pt"
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        tot_loss = 0.0
        for imgs, masks in tr_dl:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad()
            out = model(imgs)
            if loss_mode == "bce":
                loss = bce(out, masks)
            else:
                loss = bce(out, masks) + dice(out, masks)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        sched.step()

        val_masks, _ = predict_unet(model, val_recs, img_size=img_size, device=device, batch_size=batch_size)
        vm = evaluate_semantic_masks(val_masks, val_gt)
        ep_sec = time.perf_counter() - ep_t0

        rec = {
            "epoch": ep,
            "train_loss": round(tot_loss / len(tr_dl), 4),
            "val_disc_dice": vm["disc_dice"],
            "val_cup_dice": vm["cup_dice"],
            "val_mean_dice": vm["mean_dice"],
            "val_union_dice": vm["union_dice"],
            "val_mean_iou": vm["mean_iou"],
            "val_count_mae": vm["count_mae"],
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(rec)
        if ep in (1, 10, 20, 30) or vm["mean_dice"] > best_dice:
            print(
                f"[{name}] ep {ep:02d}/{epochs} | loss={rec['train_loss']:.4f} | "
                f"val Dice={rec['val_mean_dice']:.4f} (disc={rec['val_disc_dice']:.4f}, cup={rec['val_cup_dice']:.4f}) "
                f"IoU={rec['val_mean_iou']:.4f} ({ep_sec:.1f}s)"
            )
        if vm["mean_dice"] > best_dice:
            best_dice = vm["mean_dice"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": ep,
                    "encoder_name": encoder_name,
                    "encoder_weights": encoder_weights,
                    "img_size": img_size,
                    "loss_mode": loss_mode,
                    "augment": augment,
                    "val_metrics": vm,
                },
                best_ckpt,
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    size_mb = round(best_ckpt.stat().st_size / (1024 * 1024), 2)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    best_rec = max(history, key=lambda r: r["val_mean_dice"])

    return {
        "name": name,
        "encoder_name": encoder_name,
        "pretrained": encoder_weights is not None,
        "img_size": img_size,
        "loss_mode": loss_mode,
        "augment": augment,
        "epochs": epochs,
        "best_epoch": best_rec["epoch"],
        "best_val_mean_dice": best_rec["val_mean_dice"],
        "best_val_disc_dice": best_rec["val_disc_dice"],
        "best_val_cup_dice": best_rec["val_cup_dice"],
        "best_val_union_dice": best_rec["val_union_dice"],
        "best_val_mean_iou": best_rec["val_mean_iou"],
        "best_val_count_mae": best_rec["val_count_mae"],
        "train_time_min": train_min,
        "model_size_mb": size_mb,
        "checkpoint": str(best_ckpt),
        "history": history,
    }


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    train_recs = [m for m in manifest if m["split"] == "train"]
    val_recs = [m for m in manifest if m["split"] == "val"]
    test_recs = [m for m in manifest if m["split"] == "test"]
    val_gt = load_native_gt_masks(val_recs)
    test_gt = load_native_gt_masks(test_recs)

    device = get_device()
    print(f"U-Net device: {device} | train={len(train_recs)} val={len(val_recs)} test={len(test_recs)}")

    configs = [
        ("unet_r34_512_bcedice_aug", "resnet34", "imagenet", 512, "bce_dice", True),
        ("unet_r34_512_bce_only", "resnet34", "imagenet", 512, "bce", True),
        ("unet_r18_512_pretrained", "resnet18", "imagenet", 512, "bce_dice", True),
        ("unet_r34_512_scratch", "resnet34", None, 512, "bce_dice", True),
        ("unet_r34_256_bcedice_aug", "resnet34", "imagenet", 256, "bce_dice", True),
        ("unet_r34_384_bcedice_aug", "resnet34", "imagenet", 384, "bce_dice", True),
        ("unet_r34_512_noaug", "resnet34", "imagenet", 512, "bce_dice", False),
    ]

    runs = []
    for cname, enc, w, sz, lmode, aug in configs:
        res = train_one_unet(
            name=cname,
            train_recs=train_recs,
            val_recs=val_recs,
            val_gt=val_gt,
            device=device,
            encoder_name=enc,
            encoder_weights=w,
            img_size=sz,
            loss_mode=lmode,
            augment=aug,
            epochs=30,
            batch_size=8,
            seed=42,
        )
        runs.append(res)

    best_run = max(runs, key=lambda r: r["best_val_mean_dice"])
    print(f"\nBest U-Net on val: {best_run['name']} (mean Dice={best_run['best_val_mean_dice']:.4f})")

    ckpt = torch.load(best_run["checkpoint"], map_location="cpu", weights_only=False)
    best_model = smp.Unet(
        encoder_name=best_run["encoder_name"],
        encoder_weights=None,
        in_channels=3,
        classes=2,
    )
    best_model.load_state_dict(ckpt["state_dict"])
    best_model.to(device)

    test_bin_masks, test_probs = predict_unet(best_model, test_recs, img_size=best_run["img_size"], device=device, batch_size=8)
    test_metrics = evaluate_semantic_masks(test_bin_masks, test_gt)
    inf_ms = benchmark_unet_ms(best_model, test_recs, img_size=best_run["img_size"], device=device)

    print(
        f"[TEST] U-Net ({best_run['name']}): mean Dice={test_metrics['mean_dice']:.4f} "
        f"(disc={test_metrics['disc_dice']:.4f}, cup={test_metrics['cup_dice']:.4f}), "
        f"union Dice={test_metrics['union_dice']:.4f}, mean IoU={test_metrics['mean_iou']:.4f}, "
        f"count MAE={test_metrics['count_mae']:.4f}, inf={inf_ms:.2f} ms/img"
    )

    summary = {
        "device": str(device),
        "runs": runs,
        "best_run_name": best_run["name"],
        "test_metrics": test_metrics,
        "inference_ms_per_img": inf_ms,
        "train_time_min": best_run["train_time_min"],
        "model_size_mb": best_run["model_size_mb"],
    }
    (RESULTS_DIR / "unet_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        RESULTS_DIR / "unet_test_preds.npz",
        names=np.array([r["name"] for r in test_recs]),
        probs=test_probs,
        gt_masks=np.stack(test_gt, axis=0).astype(np.uint8),
    )


if __name__ == "__main__":
    main()
