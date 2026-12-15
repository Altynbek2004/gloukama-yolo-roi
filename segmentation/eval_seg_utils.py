"""Shared evaluation utilities for Lab 8 segmentation (U-Net & Mask R-CNN)."""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi
from torchmetrics.detection import MeanAveragePrecision


def dice_iou(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Compute Dice and IoU for two binary masks (boolean or 0/1)."""
    a_bin = np.asarray(a, dtype=bool)
    b_bin = np.asarray(b, dtype=bool)
    inter = int((a_bin & b_bin).sum())
    union = int((a_bin | b_bin).sum())
    denom = int(a_bin.sum() + b_bin.sum())
    dice = (2.0 * inter / denom) if denom > 0 else 1.0
    iou = (float(inter) / union) if union > 0 else 1.0
    return float(dice), float(iou)


def verify_dice_iou_unit_test() -> dict:
    """Mandatory Lab 8 unit test: two 3x3 squares shifted by 1 along both axes."""
    a = np.zeros((6, 6), dtype=bool)
    b = np.zeros((6, 6), dtype=bool)
    a[0:3, 0:3] = True
    b[1:4, 1:4] = True
    dice, iou = dice_iou(a, b)
    assert abs(iou - 4.0 / 14.0) < 1e-6, f"Expected IoU=4/14, got {iou}"
    assert abs(dice - 8.0 / 18.0) < 1e-6, f"Expected Dice=8/18, got {dice}"
    return {"iou": round(iou, 4), "dice": round(dice, 4)}


def count_connected_components(mask_2ch: np.ndarray) -> tuple[int, int, int]:
    """Count connected components per class channel and on the merged union mask."""
    _, n_disc = ndi.label(np.asarray(mask_2ch[0] > 0, dtype=np.uint8))
    _, n_cup = ndi.label(np.asarray(mask_2ch[1] > 0, dtype=np.uint8))
    union = (mask_2ch[0] > 0) | (mask_2ch[1] > 0)
    _, n_union = ndi.label(union.astype(np.uint8))
    return int(n_disc), int(n_cup), int(n_union)


def evaluate_semantic_masks(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
) -> dict:
    """Evaluate 2-channel binary masks [2, H, W] (ch0=optic_disc, ch1=optic_cup)."""
    disc_dices, cup_dices, union_dices = [], [], []
    disc_ious, cup_ious, union_ious = [], [], []
    count_abs_errs, union_count_abs_errs = [], []

    for pm, gm in zip(pred_masks, gt_masks):
        dd, di = dice_iou(pm[0], gm[0])
        cd, ci = dice_iou(pm[1], gm[1])
        ud, ui = dice_iou(pm[0] | pm[1], gm[0] | gm[1])
        disc_dices.append(dd)
        cup_dices.append(cd)
        union_dices.append(ud)
        disc_ious.append(di)
        cup_ious.append(ci)
        union_ious.append(ui)

        n_d, n_c, n_u = count_connected_components(pm)
        # GT always has 2 instances (1 disc + 1 cup) per fundus image
        count_abs_errs.append(abs((n_d + n_c) - 2))
        union_count_abs_errs.append(abs(n_u - 2))

    mean_dice = 0.5 * (float(np.mean(disc_dices)) + float(np.mean(cup_dices)))
    mean_iou = 0.5 * (float(np.mean(disc_ious)) + float(np.mean(cup_ious)))
    return {
        "disc_dice": round(float(np.mean(disc_dices)), 4),
        "cup_dice": round(float(np.mean(cup_dices)), 4),
        "mean_dice": round(mean_dice, 4),
        "union_dice": round(float(np.mean(union_dices)), 4),
        "disc_iou": round(float(np.mean(disc_ious)), 4),
        "cup_iou": round(float(np.mean(cup_ious)), 4),
        "mean_iou": round(mean_iou, 4),
        "union_iou": round(float(np.mean(union_ious)), 4),
        "count_mae": round(float(np.mean(count_abs_errs)), 4),
        "union_count_mae": round(float(np.mean(union_count_abs_errs)), 4),
    }


def evaluate_mask_rcnn_predictions(
    preds: list[dict],
    gt_masks_2ch: list[np.ndarray],
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
) -> dict:
    """Evaluate Mask R-CNN outputs on both Mask AP (segm) and semantic union/per-class Dice & IoU.

    Each item in `preds` has keys: 'masks' [N, H, W] float probs, 'labels' [N] in {1, 2}, 'scores' [N].
    """
    tm_preds, tm_targets = [], []
    sem_preds = []
    tp = fp = fn = 0
    instance_abs_errs = []

    for pred, gt2 in zip(preds, gt_masks_2ch):
        scores = np.asarray(pred["scores"], dtype=np.float32)
        labels = np.asarray(pred["labels"], dtype=np.int64)
        masks_prob = np.asarray(pred["masks"], dtype=np.float32)
        h, w = gt2.shape[1], gt2.shape[2]
        if masks_prob.size == 0:
            masks_prob = np.zeros((0, h, w), dtype=np.float32)

        keep = scores >= score_thresh
        f_scores = scores[keep]
        f_labels = labels[keep]
        f_masks_bin = (masks_prob[keep] >= mask_thresh)

        tm_preds.append(
            {
                "masks": torch.tensor(f_masks_bin, dtype=torch.bool),
                "scores": torch.tensor(f_scores, dtype=torch.float32),
                "labels": torch.tensor(f_labels, dtype=torch.int64),
            }
        )
        gt_masks_inst = np.stack([gt2[0] > 0, gt2[1] > 0], axis=0)
        gt_labels_inst = np.array([1, 2], dtype=np.int64)
        tm_targets.append(
            {
                "masks": torch.tensor(gt_masks_inst, dtype=torch.bool),
                "labels": torch.tensor(gt_labels_inst, dtype=torch.int64),
            }
        )

        # Build 2-channel semantic mask from filtered instances
        sem = np.zeros((2, h, w), dtype=bool)
        for m, lbl in zip(f_masks_bin, f_labels):
            if lbl in (1, 2):
                sem[lbl - 1] |= m
        sem_preds.append(sem)
        instance_abs_errs.append(abs(int(len(f_labels)) - 2))

        # Instance-level P/R at mask IoU >= 0.5
        for cid in (1, 2):
            pm_c = f_masks_bin[f_labels == cid]
            ps_c = f_scores[f_labels == cid]
            if len(ps_c) > 0:
                pm_c = pm_c[np.argsort(-ps_c)]
            gm_c = gt2[cid - 1] > 0
            matched = False
            c_tp = 0
            for m_pred in pm_c:
                _, iou_val = dice_iou(m_pred, gm_c)
                if iou_val >= 0.5 and not matched:
                    matched = True
                    c_tp += 1
            tp += c_tp
            fp += len(pm_c) - c_tp
            fn += 0 if matched else 1

    metric = MeanAveragePrecision(iou_type="segm", class_metrics=True)
    metric.update(tm_preds, tm_targets)
    res = metric.compute()

    sem_metrics = evaluate_semantic_masks(sem_preds, gt_masks_2ch)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    per_class_map = {}
    if res.get("classes", torch.tensor([])).ndim > 0:
        for cid, mv in zip(res["classes"].tolist(), res["map_per_class"].tolist()):
            per_class_map[int(cid)] = round(float(mv), 4)

    return {
        **sem_metrics,
        "instance_count_mae": round(float(np.mean(instance_abs_errs)), 4),
        "mask_map_50": round(float(res["map_50"]), 4),
        "mask_map_50_95": round(float(res["map"]), 4),
        "per_class_mask_map": per_class_map,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


if __name__ == "__main__":
    ut = verify_dice_iou_unit_test()
    print("dice_iou unit test passed:", ut)
