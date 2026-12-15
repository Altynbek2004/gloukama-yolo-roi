"""Prepare patient-grouped optic disc & optic cup object detection dataset (SMDG-19 / PAPILA).

Exports:
- Computer Vision/dataset/splits.csv
- Computer Vision/dataset/annotations.json
- Computer Vision/dataset/{images,labels}/{train,val,test}/...
- Computer Vision/dataset/data.yaml
- Computer Vision/visualizations/gt_sanity_check_5_samples.png
"""
from __future__ import annotations

import glob
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CV_DIR = ROOT / "Computer Vision"
DATASET_DIR = CV_DIR / "dataset"
VIS_DIR = CV_DIR / "visualizations"

FUNDUS_DIR = ROOT / "data" / "full-fundus" / "full-fundus"
DISC_DIR = ROOT / "data" / "optic-disc" / "optic-disc"
CUP_DIR = ROOT / "data" / "optic-cup" / "optic-cup"
META_CSV = ROOT / "data" / "metadata - standardized.csv"

SEED = 42


def mask_to_xyxy(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask > 127)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Empty binary mask encountered")
    h, w = mask.shape[:2]
    x1 = max(0, int(xs.min()))
    y1 = max(0, int(ys.min()))
    x2 = min(w, int(xs.max()) + 1)
    y2 = min(h, int(ys.max()) + 1)
    assert x2 > x1 and y2 > y1, f"Degenerate box: {[x1, y1, x2, y2]}"
    return [x1, y1, x2, y2]


def xyxy_to_yolo(box: list[int], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return cx, cy, bw, bh


def yolo_to_xyxy(cx: float, cy: float, bw: float, bh: float, width: int, height: int) -> list[float]:
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return [x1, y1, x2, y2]


def main() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    disc_map = {Path(p).stem: Path(p) for p in glob.glob(str(DISC_DIR / "**" / "*.*"), recursive=True)}
    cup_map = {Path(p).stem: Path(p) for p in glob.glob(str(CUP_DIR / "**" / "*.*"), recursive=True)}
    fundus_map = {Path(p).stem: Path(p) for p in glob.glob(str(FUNDUS_DIR / "**" / "*.*"), recursive=True)}

    meta = pd.read_csv(META_CSV, low_memory=False)
    valid_names = set(disc_map) & set(cup_map) & set(fundus_map)
    sub = meta[meta["names"].isin(valid_names) & meta["patient_id"].notna()].copy()
    sub = sub.sort_values("names").reset_index(drop=True)

    unique_patients = sorted(sub["patient_id"].astype(str).unique().tolist())
    rng = random.Random(SEED)
    rng.shuffle(unique_patients)

    n_total_p = len(unique_patients)
    n_train_p = int(round(0.70 * n_total_p))
    n_val_p = int(round(0.15 * n_total_p))
    train_p = set(unique_patients[:n_train_p])
    val_p = set(unique_patients[n_train_p : n_train_p + n_val_p])
    test_p = set(unique_patients[n_train_p + n_val_p :])

    assert len(train_p & val_p) == 0, "Train/Val patient leakage!"
    assert len(train_p & test_p) == 0, "Train/Test patient leakage!"
    assert len(val_p & test_p) == 0, "Val/Test patient leakage!"
    assert len(train_p) + len(val_p) + len(test_p) == n_total_p

    patient_to_split = {p: "train" for p in train_p}
    patient_to_split.update({p: "val" for p in val_p})
    patient_to_split.update({p: "test" for p in test_p})

    records = []
    annotations = []

    for _, row in sub.iterrows():
        name = str(row["names"])
        pid = str(row["patient_id"])
        split = patient_to_split[pid]
        img_path = fundus_map[name]
        disc_path = disc_map[name]
        cup_path = cup_map[name]

        img = cv2.imread(str(img_path))
        disc_mask = cv2.imread(str(disc_path), cv2.IMREAD_GRAYSCALE)
        cup_mask = cv2.imread(str(cup_path), cv2.IMREAD_GRAYSCALE)
        if img is None or disc_mask is None or cup_mask is None:
            raise FileNotFoundError(f"Failed to read image/masks for {name}")

        h, w = img.shape[:2]
        assert disc_mask.shape[:2] == (h, w) and cup_mask.shape[:2] == (h, w)

        disc_box = mask_to_xyxy(disc_mask)
        cup_box = mask_to_xyxy(cup_mask)

        dst_img = DATASET_DIR / "images" / split / f"{name}{img_path.suffix}"
        shutil.copy2(img_path, dst_img)

        dst_lbl = DATASET_DIR / "labels" / split / f"{name}.txt"
        yolo_lines = []
        for cls_id, box in ((0, disc_box), (1, cup_box)):
            cx, cy, bw, bh = xyxy_to_yolo(box, w, h)
            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        dst_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        diag = int(row["types"]) if pd.notna(row["types"]) else -1
        eye = str(row["eye"]) if pd.notna(row["eye"]) else ""
        records.append(
            {
                "name": name,
                "patient_id": pid,
                "eye": eye,
                "types": diag,
                "split": split,
                "width": w,
                "height": h,
                "image_rel_path": f"dataset/images/{split}/{dst_img.name}",
                "disc_box": json.dumps(disc_box),
                "cup_box": json.dumps(cup_box),
            }
        )
        annotations.append(
            {
                "name": name,
                "patient_id": pid,
                "eye": eye,
                "types": diag,
                "split": split,
                "width": w,
                "height": h,
                "image_path": str(dst_img),
                # torchvision labels: 1 = optic_disc, 2 = optic_cup (0 reserved for background)
                "boxes": [disc_box, cup_box],
                "labels": [1, 2],
            }
        )

    splits_df = pd.DataFrame(records)
    splits_df.to_csv(DATASET_DIR / "splits.csv", index=False)
    (DATASET_DIR / "annotations.json").write_text(json.dumps(annotations, indent=2), encoding="utf-8")

    data_yaml = (
        f"path: {DATASET_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: optic_disc\n"
        "  1: optic_cup\n"
    )
    (DATASET_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8")

    # Round-trip verification: YOLO txt -> pixel xyxy vs annotations.json
    max_err = 0.0
    for ann in annotations:
        lbl_path = DATASET_DIR / "labels" / ann["split"] / f"{ann['name']}.txt"
        lines = [ln.strip().split() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2
        for idx, parts in enumerate(lines):
            cls_id = int(parts[0])
            assert cls_id == idx
            cx, cy, bw, bh = map(float, parts[1:])
            rec_box = yolo_to_xyxy(cx, cy, bw, bh, ann["width"], ann["height"])
            gt_box = ann["boxes"][idx]
            err = max(abs(a - b) for a, b in zip(rec_box, gt_box))
            max_err = max(max_err, err)
    assert max_err < 0.5, f"Round-trip bbox error too high: {max_err}"

    # Plot 5 sanity-check samples (3 train, 2 val)
    train_anns = [a for a in annotations if a["split"] == "train"]
    val_anns = [a for a in annotations if a["split"] == "val"]
    sample_anns = [train_anns[0], train_anns[60], train_anns[150], val_anns[0], val_anns[30]]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.4), dpi=150)
    cls_names = {1: "optic_disc (1/0)", 2: "optic_cup (2/1)"}
    cls_colors = {1: "#00FF66", 2: "#00E5FF"}
    for ax, ann in zip(axes, sample_anns):
        rgb = cv2.cvtColor(cv2.imread(ann["image_path"]), cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        for box, lbl in zip(ann["boxes"], ann["labels"]):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor=cls_colors[lbl], facecolor="none"
            )
            ax.add_patch(rect)
            y_text = max(14, y1 - 5) if lbl == 1 else min(ann["height"] - 6, y2 + 14)
            ax.text(
                x1,
                y_text,
                f"{cls_names[lbl]} [{x2 - x1}x{y2 - y1}]",
                color=cls_colors[lbl],
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.65, pad=1.5, edgecolor="none"),
            )
        ax.set_title(f"{ann['name']} ({ann['split']})\nPID: {ann['patient_id']} | {ann['eye']}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Sanity Check: Ground-Truth Bounding Boxes from Optic Disc & Cup Masks (512x512)", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(VIS_DIR / "gt_sanity_check_5_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Prepared {len(annotations)} images across {n_total_p} patients (0 patient leakage).")
    for sp in ("train", "val", "test"):
        sp_df = splits_df[splits_df["split"] == sp]
        print(f"  {sp:5s}: {len(sp_df):3d} images | {sp_df['patient_id'].nunique():3d} patients | {len(sp_df)*2:3d} boxes")
    print(f"Max YOLO round-trip error: {max_err:.6f} px")


if __name__ == "__main__":
    main()
