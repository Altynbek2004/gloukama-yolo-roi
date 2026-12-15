"""Prepare Lab 8 segmentation manifest & visualizations reusing the exact Lab 7 patient split."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from eval_seg_utils import verify_dice_iou_unit_test

ROOT = Path(__file__).resolve().parent.parent.parent
LAB7_SPLITS = ROOT / "detection" / "dataset" / "splits.csv"
LAB8_DIR = ROOT / "segmentation"
DATASET_DIR = LAB8_DIR / "dataset"
RESULTS_DIR = LAB8_DIR / "results"
VIS_DIR = LAB8_DIR / "visualizations"

FUNDUS_DIR = ROOT / "data" / "full-fundus" / "full-fundus"
DISC_DIR = ROOT / "data" / "optic-disc" / "optic-disc"
CUP_DIR = ROOT / "data" / "optic-cup" / "optic-cup"


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    unit_test = verify_dice_iou_unit_test()
    shutil.copy2(LAB7_SPLITS, DATASET_DIR / "splits.csv")
    df = pd.read_csv(LAB7_SPLITS)

    # Verify patient disjointness
    train_p = set(df[df["split"] == "train"]["patient_id"].astype(str))
    val_p = set(df[df["split"] == "val"]["patient_id"].astype(str))
    test_p = set(df[df["split"] == "test"]["patient_id"].astype(str))
    assert len(train_p & val_p) == 0
    assert len(train_p & test_p) == 0
    assert len(val_p & test_p) == 0

    manifest = []
    disc_areas, cup_areas = [], []
    total_separate_instances = 0
    total_merged_instances = 0
    disc_cc_gt1 = cup_cc_gt1 = 0

    for _, row in df.iterrows():
        name = str(row["name"])
        img_path = FUNDUS_DIR / f"{name}.png"
        disc_path = DISC_DIR / f"{name}.png"
        cup_path = CUP_DIR / f"{name}.png"
        assert img_path.exists() and disc_path.exists() and cup_path.exists(), f"Missing file for {name}"

        md = (cv2.imread(str(disc_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        mc = (cv2.imread(str(cup_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        _, nd = ndi.label(md)
        _, nc = ndi.label(mc)
        _, nu = ndi.label(((md > 0) | (mc > 0)).astype(np.uint8))

        if nd > 1:
            disc_cc_gt1 += 1
        if nc > 1:
            cup_cc_gt1 += 1
        total_separate_instances += int(nd + nc)
        total_merged_instances += int(nu)

        disc_areas.append(int(md.sum()))
        cup_areas.append(int(mc.sum()))

        manifest.append(
            {
                "name": name,
                "patient_id": str(row["patient_id"]),
                "eye": str(row["eye"]),
                "types": int(row["types"]),
                "split": str(row["split"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "image_path": str(img_path),
                "disc_mask_path": str(disc_path),
                "cup_mask_path": str(cup_path),
                "disc_area_px": int(md.sum()),
                "cup_area_px": int(mc.sum()),
            }
        )

    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stats = {
        "unit_test_dice_iou": unit_test,
        "n_images": len(manifest),
        "n_patients": len(train_p | val_p | test_p),
        "splits": {
            sp: {
                "images": int((df["split"] == sp).sum()),
                "patients": int(df[df["split"] == sp]["patient_id"].nunique()),
                "instances": int((df["split"] == sp).sum() * 2),
            }
            for sp in ("train", "val", "test")
        },
        "total_separate_instances": total_separate_instances,
        "total_merged_union_components": total_merged_instances,
        "instances_lost_if_merged": total_separate_instances - total_merged_instances,
        "disc_cc_gt1_images": disc_cc_gt1,
        "cup_cc_gt1_images": cup_cc_gt1,
        "disc_area_px_min_med_max": [int(min(disc_areas)), int(np.median(disc_areas)), int(max(disc_areas))],
        "cup_area_px_min_med_max": [int(min(cup_areas)), int(np.median(cup_areas)), int(max(cup_areas))],
    }
    (RESULTS_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Draw 5 GT mask overlay samples (3 train, 2 val)
    train_recs = [m for m in manifest if m["split"] == "train"]
    val_recs = [m for m in manifest if m["split"] == "val"]
    samples = [train_recs[0], train_recs[60], train_recs[150], val_recs[0], val_recs[30]]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), dpi=150)
    for ax, rec in zip(axes, samples):
        rgb = cv2.cvtColor(cv2.imread(rec["image_path"]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        md = cv2.imread(rec["disc_mask_path"], cv2.IMREAD_GRAYSCALE) > 127
        mc = cv2.imread(rec["cup_mask_path"], cv2.IMREAD_GRAYSCALE) > 127

        overlay = rgb.copy()
        # Green tint for disc, cyan tint for cup
        disc_only = md & (~mc)
        overlay[disc_only] = overlay[disc_only] * 0.55 + np.array([0.0, 0.9, 0.3]) * 0.45
        overlay[mc] = overlay[mc] * 0.50 + np.array([0.0, 0.85, 1.0]) * 0.50

        ax.imshow(np.clip(overlay, 0, 1))
        ax.contour(md.astype(np.uint8), levels=[0.5], colors=["#00FF66"], linewidths=1.6)
        ax.contour(mc.astype(np.uint8), levels=[0.5], colors=["#00E5FF"], linewidths=1.6)
        ax.set_title(
            f"{rec['name']} ({rec['split']})\nPID: {rec['patient_id']} | disc={rec['disc_area_px']} cup={rec['cup_area_px']} px",
            fontsize=8.5,
        )
        ax.axis("off")

    plt.suptitle("Lab 8 Sanity Check: Ground-Truth Segmentation Masks (Green=optic_disc, Cyan=optic_cup)", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(VIS_DIR / "gt_masks_5_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Lab 8 dataset prepared successfully:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
