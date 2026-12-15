"""Shared detection evaluation utilities for Faster R-CNN and YOLOv8."""
from __future__ import annotations

import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes1 [N, 4] and boxes2 [M, 4] in xyxy format."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_detection_metrics(
    preds: list[dict],
    targets: list[dict],
    score_thresh: float = 0.5,
    iou_thresh: float = 0.5,
) -> dict:
    """Compute unfiltered mAP@0.5 / mAP@0.5:0.95 and thresholded Precision/Recall/F1.

    mAP is always computed across ALL predicted boxes (no confidence cutoff), while
    Precision/Recall/F1 are evaluated at `score_thresh` and greedy IoU >= `iou_thresh`.
    Expects labels in {1: optic_disc, 2: optic_cup} for both preds and targets.
    """
    raw_preds = []
    tm_targets = []
    tp = fp = fn = 0
    per_cls = {1: {"tp": 0, "fp": 0, "fn": 0}, 2: {"tp": 0, "fp": 0, "fn": 0}}

    for p, t in zip(preds, targets):
        scores = np.asarray(p["scores"], dtype=np.float32)
        boxes = np.asarray(p["boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(p["labels"], dtype=np.int64)

        raw_preds.append(
            {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "scores": torch.tensor(scores, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
            }
        )
        t_boxes = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
        t_labels = np.asarray(t["labels"], dtype=np.int64)
        tm_targets.append(
            {
                "boxes": torch.tensor(t_boxes, dtype=torch.float32),
                "labels": torch.tensor(t_labels, dtype=torch.int64),
            }
        )

        keep = scores >= score_thresh
        p_boxes = boxes[keep]
        p_labels = labels[keep]
        p_scores = scores[keep]

        # Greedy per-class matching sorted by descending confidence
        for cls_id in (1, 2):
            p_mask = p_labels == cls_id
            t_mask = t_labels == cls_id
            pb = p_boxes[p_mask]
            ps = p_scores[p_mask]
            tb = t_boxes[t_mask]
            if len(ps) > 0:
                order = np.argsort(-ps)
                pb = pb[order]
            matched_gt = set()
            cls_tp = 0
            if len(pb) > 0 and len(tb) > 0:
                ious = box_iou_matrix(pb, tb)
                for i in range(len(pb)):
                    best_j = int(np.argmax(ious[i]))
                    if ious[i, best_j] >= iou_thresh and best_j not in matched_gt:
                        matched_gt.add(best_j)
                        cls_tp += 1
            cls_fp = len(pb) - cls_tp
            cls_fn = len(tb) - cls_tp
            tp += cls_tp
            fp += cls_fp
            fn += cls_fn
            per_cls[cls_id]["tp"] += cls_tp
            per_cls[cls_id]["fp"] += cls_fp
            per_cls[cls_id]["fn"] += cls_fn

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    metric.update(raw_preds, tm_targets)
    res = metric.compute()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    classes_tensor = res.get("classes", torch.tensor([]))
    map_per_class = res.get("map_per_class", torch.tensor([]))
    per_class_map = {}
    if classes_tensor.ndim > 0:
        for cid, mval in zip(classes_tensor.tolist(), map_per_class.tolist()):
            per_class_map[int(cid)] = round(float(mval), 4)

    # Also compute per-class AP@0.5 on unfiltered predictions
    per_class_map50 = {}
    for cid in (1, 2):
        m_cls = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
        cp, ct = [], []
        for rp_item, tt_item in zip(raw_preds, tm_targets):
            pm = rp_item["labels"] == cid
            tm = tt_item["labels"] == cid
            cp.append(
                {
                    "boxes": rp_item["boxes"][pm],
                    "scores": rp_item["scores"][pm],
                    "labels": rp_item["labels"][pm],
                }
            )
            ct.append({"boxes": tt_item["boxes"][tm], "labels": tt_item["labels"][tm]})
        m_cls.update(cp, ct)
        r_cls = m_cls.compute()
        per_class_map50[cid] = round(float(r_cls["map_50"]), 4)

    per_cls_pr = {}
    for cid in (1, 2):
        c_tp = per_cls[cid]["tp"]
        c_fp = per_cls[cid]["fp"]
        c_fn = per_cls[cid]["fn"]
        cp = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        cr = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        per_cls_pr[cid] = {
            "precision": round(cp, 4),
            "recall": round(cr, 4),
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
        }

    return {
        "map_50": round(float(res["map_50"]), 4),
        "map_50_95": round(float(res["map"]), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_class_map_50_95": per_class_map,
        "per_class_map_50": per_class_map50,
        "per_class_pr": per_cls_pr,
    }


def patient_bootstrap_detection_ci(
    preds: list[dict],
    targets: list[dict],
    patient_ids: list[str],
    score_thresh: float = 0.5,
    iou_thresh: float = 0.5,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Cluster-bootstrap 95% CIs by unique patient_id for detection metrics."""
    rng = np.random.default_rng(seed)
    pid_to_indices: dict[str, list[int]] = {}
    for idx, pid in enumerate(patient_ids):
        pid_to_indices.setdefault(str(pid), []).append(idx)
    clusters = list(pid_to_indices.values())
    n_clusters = len(clusters)

    # Pre-build tensors and per-image counts once for fast resampling
    raw_preds, tm_targets = [], []
    img_counts = []
    for p, t in zip(preds, targets):
        scores = np.asarray(p["scores"], dtype=np.float32)
        boxes = np.asarray(p["boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(p["labels"], dtype=np.int64)
        raw_preds.append(
            {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "scores": torch.tensor(scores, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
            }
        )
        t_boxes = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
        t_labels = np.asarray(t["labels"], dtype=np.int64)
        tm_targets.append(
            {
                "boxes": torch.tensor(t_boxes, dtype=torch.float32),
                "labels": torch.tensor(t_labels, dtype=torch.int64),
            }
        )
        keep = scores >= score_thresh
        pb_all, pl_all, ps_all = boxes[keep], labels[keep], scores[keep]
        tp_i = fp_i = fn_i = 0
        for cid in (1, 2):
            pm, tm = pl_all == cid, t_labels == cid
            pb, ps, tb = pb_all[pm], ps_all[pm], t_boxes[tm]
            if len(ps) > 0:
                pb = pb[np.argsort(-ps)]
            matched = set()
            c_tp = 0
            if len(pb) > 0 and len(tb) > 0:
                ious = box_iou_matrix(pb, tb)
                for ii in range(len(pb)):
                    bj = int(np.argmax(ious[ii]))
                    if ious[ii, bj] >= iou_thresh and bj not in matched:
                        matched.add(bj)
                        c_tp += 1
            tp_i += c_tp
            fp_i += len(pb) - c_tp
            fn_i += len(tb) - c_tp
        img_counts.append((tp_i, fp_i, fn_i))

    # Pre-split per-class tensors for AP@0.5
    cls_tensors = {}
    for cid in (1, 2):
        cls_tensors[cid] = (
            [
                {
                    "boxes": rp["boxes"][rp["labels"] == cid],
                    "scores": rp["scores"][rp["labels"] == cid],
                    "labels": rp["labels"][rp["labels"] == cid],
                }
                for rp in raw_preds
            ],
            [
                {"boxes": tt["boxes"][tt["labels"] == cid], "labels": tt["labels"][tt["labels"] == cid]}
                for tt in tm_targets
            ],
        )

    vals: dict[str, list[float]] = {
        "map_50": [],
        "map_50_95": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "disc_ap50": [],
        "disc_ap50_95": [],
        "cup_ap50": [],
        "cup_ap50_95": [],
    }
    for _ in range(n_boot):
        picked_clusters = rng.integers(0, n_clusters, size=n_clusters)
        idxs = [i for c in picked_clusters for i in clusters[c]]

        b_tp = sum(img_counts[i][0] for i in idxs)
        b_fp = sum(img_counts[i][1] for i in idxs)
        b_fn = sum(img_counts[i][2] for i in idxs)
        bp = b_tp / (b_tp + b_fp) if (b_tp + b_fp) > 0 else 0.0
        br = b_tp / (b_tp + b_fn) if (b_tp + b_fn) > 0 else 0.0
        bf1 = 2 * bp * br / (bp + br) if (bp + br) > 0 else 0.0
        vals["precision"].append(bp)
        vals["recall"].append(br)
        vals["f1"].append(bf1)

        m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
        m.update([raw_preds[i] for i in idxs], [tm_targets[i] for i in idxs])
        r = m.compute()
        vals["map_50"].append(float(r["map_50"]))
        vals["map_50_95"].append(float(r["map"]))
        c_t = r.get("classes", torch.tensor([])).tolist()
        m_t = r.get("map_per_class", torch.tensor([])).tolist()
        cmap = dict(zip(c_t, m_t))
        vals["disc_ap50_95"].append(float(cmap.get(1, np.nan)))
        vals["cup_ap50_95"].append(float(cmap.get(2, np.nan)))

        for cid, key in ((1, "disc_ap50"), (2, "cup_ap50")):
            mc = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
            cp, ct = cls_tensors[cid]
            mc.update([cp[i] for i in idxs], [ct[i] for i in idxs])
            vals[key].append(float(mc.compute()["map_50"]))

    cis = {}
    for k, arr in vals.items():
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        cis[k] = [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return cis
