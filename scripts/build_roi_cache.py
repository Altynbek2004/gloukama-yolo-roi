"""Build a 2-stage YOLOv8s optic-disc ROI-cropped memmap cache for glaucoma classification.

Run:
  .venv/bin/python -u scripts/build_roi_cache.py \
      --splits outputs/splits_with_eyepacs.csv \
      --size 224 --tag roi_eyepacs --scale 2.0
"""
from __future__ import annotations

import argparse
import sys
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
import torch
from tqdm import tqdm
from ultralytics import YOLO

import config
from src.data.cache import cache_path, preprocess


def crop_square_roi(img_rgb: np.ndarray, box_xyxy: np.ndarray, scale: float, out_size: int) -> tuple[np.ndarray, int]:
    """Crop a padded square ROI around `box_xyxy` with side = scale * max(w, h) and resize."""
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = map(float, box_xyxy)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    d = max(x2 - x1, y2 - y1)
    side = max(32, int(round(scale * d)))

    ix1 = int(round(cx - side / 2.0))
    iy1 = int(round(cy - side / 2.0))
    ix2 = ix1 + side
    iy2 = iy1 + side

    pad_left = max(0, -ix1)
    pad_top = max(0, -iy1)
    pad_right = max(0, ix2 - w)
    pad_bottom = max(0, iy2 - h)

    cx1 = max(0, ix1)
    cy1 = max(0, iy1)
    cx2 = min(w, ix2)
    cy2 = min(h, iy2)

    patch = img_rgb[cy1:cy2, cx1:cx2]
    if pad_left or pad_top or pad_right or pad_bottom:
        patch = cv2.copyMakeBorder(
            patch, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )

    interp = cv2.INTER_AREA if patch.shape[0] >= out_size else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (out_size, out_size), interpolation=interp)
    return resized, side


def pick_best_disc_box(res) -> tuple[np.ndarray | None, float]:
    """Return highest-confidence class-0 (optic_disc) xyxy box or (None, 0.0)."""
    if res.boxes is None or len(res.boxes) == 0:
        return None, 0.0
    cls = res.boxes.cls.detach().cpu().numpy()
    mask = cls == 0
    if not np.any(mask):
        return None, 0.0
    boxes = res.boxes.xyxy.detach().cpu().numpy()[mask]
    confs = res.boxes.conf.detach().cpu().numpy()[mask]
    best_i = int(np.argmax(confs))
    return boxes[best_i], float(confs[best_i])


def save_montage(df: pd.DataFrame, arr: np.ndarray, out_path: Path, seed: int = 42) -> None:
    sources = ["OIA", "EyePACS_AIROGS", "G1020", "REFUGE1", "ORIGA", "PAPILA", "DRISHTI"]
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(sources), 3, figsize=(9.5, 2.8 * len(sources)), dpi=140)
    for r_idx, src in enumerate(sources):
        sub = df[(df["source"] == src) & (df["split"] != "excluded")]
        picks = rng.choice(sub.index.to_numpy(), size=min(3, len(sub)), replace=False)
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            if c_idx < len(picks):
                row_idx = int(picks[c_idx])
                row = df.iloc[row_idx]
                ax.imshow(arr[row_idx])
                ax.set_title(f"{src} | {row['name']}\ndet={row['detected']} conf={row['conf']:.2f}", fontsize=8)
            ax.axis("off")
    plt.suptitle("YOLOv8s Optic-Disc ROI Crops (224x224, scale=2.0)", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(config.OUTPUT_DIR / "splits_with_eyepacs.csv"))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--tag", default="roi_eyepacs")
    ap.add_argument("--scale", type=float, default=2.0)
    default_yolo = next(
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
    ap.add_argument("--weights", default=str(default_yolo))
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    df = pd.read_csv(args.splits)
    out_cache = cache_path(args.size, "plain", args.tag)
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out_cache, mode="w+", dtype=np.uint8, shape=(len(df), args.size, args.size, 3))

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Building ROI cache: {out_cache} | rows={len(df)} | device={device} | scale={args.scale}")
    model = YOLO(args.weights)

    audit_rows = [None] * len(df)
    active_indices = df.index[df["split"] != "excluded"].tolist()
    for idx in df.index[df["split"] == "excluded"].tolist():
        r = df.iloc[idx]
        audit_rows[idx] = {
            "name": r["name"],
            "source": r["source"],
            "split": r["split"],
            "detected": False,
            "conf": 0.0,
            "x1": np.nan,
            "y1": np.nan,
            "x2": np.nan,
            "y2": np.nan,
            "crop_side": 0,
        }

    for start in tqdm(range(0, len(active_indices), args.batch), desc="YOLOv8s ROI", mininterval=20):
        batch_idx = active_indices[start : start + args.batch]
        batch_paths = [str(df.iloc[i]["path"]) for i in batch_idx]
        results = model.predict(batch_paths, imgsz=640, conf=0.15, device=device, verbose=False)

        for idx, res in zip(batch_idx, results):
            r = df.iloc[idx]
            img_path = str(r["path"])
            box, conf = pick_best_disc_box(res)

            if box is None:
                res_low = model.predict(img_path, imgsz=640, conf=0.03, device=device, verbose=False)[0]
                box, conf = pick_best_disc_box(res_low)

            if box is not None:
                img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                roi, side = crop_square_roi(img_rgb, box, scale=args.scale, out_size=args.size)
                arr[idx] = roi
                audit_rows[idx] = {
                    "name": r["name"],
                    "source": r["source"],
                    "split": r["split"],
                    "detected": True,
                    "conf": round(conf, 4),
                    "x1": round(float(box[0]), 2),
                    "y1": round(float(box[1]), 2),
                    "x2": round(float(box[2]), 2),
                    "y2": round(float(box[3]), 2),
                    "crop_side": side,
                }
            else:
                arr[idx] = preprocess(img_path, args.size, prep="plain")
                audit_rows[idx] = {
                    "name": r["name"],
                    "source": r["source"],
                    "split": r["split"],
                    "detected": False,
                    "conf": 0.0,
                    "x1": np.nan,
                    "y1": np.nan,
                    "x2": np.nan,
                    "y2": np.nan,
                    "crop_side": 0,
                }

    arr.flush()
    audit_df = pd.DataFrame(audit_rows)
    audit_csv = config.OUTPUT_DIR / "roi_boxes_eyepacs.csv"
    audit_df.to_csv(audit_csv, index=False)

    print("\nPer-source optic-disc detection rates (active splits):")
    active_audit = audit_df[audit_df["split"] != "excluded"]
    for src, grp in active_audit.groupby("source"):
        n_det = int(grp["detected"].sum())
        n_tot = len(grp)
        print(f"  {src:15s}: {n_det:5d}/{n_tot:5d} ({100.0 * n_det / n_tot:6.2f}%) | mean_conf={grp.loc[grp['detected'], 'conf'].mean():.3f}")

    montage_path = config.OUTPUT_DIR / "figures" / "roi_crop_montage.jpg"
    save_montage(audit_df, arr, montage_path)
    print(f"\nSaved cache: {out_cache} {arr.shape}")
    print(f"Saved audit: {audit_csv}")
    print(f"Saved montage: {montage_path}")


if __name__ == "__main__":
    main()
