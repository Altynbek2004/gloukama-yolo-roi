"""Recompute classification, OOF YOLOv8s vCDR fusion, and Full-vs-ROI paired cluster bootstrap for MDPI revision.

Implements:
- Point 4: Patient-clustered bootstrap 95% CIs (by patient_id when present, else image name).
- Point 5: 5-fold stratified out-of-fold (OOF) logistic meta-fusion for Ensemble-3 + YOLOv8s vCDR.
- Point 6: External Primary cohort (REFUGE1 + ORIGA + DRISHTI-GS, N=1,551) excluding PAPILA and G1020.
- Point 7: Paired cluster-bootstrap significance tests comparing Full ResNet-50 vs YOLOv8s ROI ResNet-50
  on the same backbone (both base and TTA) and Grand Ensemble-4.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

import config
from src.models.evaluate import ece
from src.utils.metrics import compute_metrics, youden_threshold

OUT_DIR = ROOT / "outputs" / "mdpi_revision"


def logit_arr(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def sigmoid_arr(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def calibrate_prob(p: np.ndarray, thr: float) -> np.ndarray:
    thr_c = min(max(float(thr), 1e-4), 1.0 - 1e-4)
    thr_logit = math.log(thr_c / (1.0 - thr_c))
    return sigmoid_arr(logit_arr(p) - thr_logit)


def load_preds(run_name: str, tta: bool = False) -> tuple[pd.DataFrame, float]:
    run_dir = config.OUTPUT_DIR / "runs" / run_name
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    fname = "preds_tta.csv" if tta and (run_dir / "preds_tta.csv").exists() else "preds.csv"
    df = pd.read_csv(run_dir / fname)
    return df, float(ck["thr"])


def fit_oof_vcdr_meta(
    p_cols: list[np.ndarray],
    vcdr_raw: np.ndarray,
    y: np.ndarray,
    val_mask: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """5-fold stratified OOF logistic stacking with fold-local median imputation for vCDR."""
    val_idx = np.where(val_mask)[0]
    y_val = y[val_idx]
    probs = np.zeros(len(y), dtype=np.float64)

    X_logits = np.column_stack([logit_arr(c) for c in p_cols])

    def _build_X(indices: np.ndarray, fill_med: float) -> np.ndarray:
        v = np.where(np.isfinite(vcdr_raw[indices]), vcdr_raw[indices], fill_med)
        return np.column_stack([X_logits[indices], v])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(val_idx, y_val):
        tr_idx = val_idx[tr]
        te_idx = val_idx[te]
        med = float(np.nanmedian(vcdr_raw[tr_idx]))
        sc = StandardScaler()
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(sc.fit_transform(_build_X(tr_idx, med)), y[tr_idx])
        probs[te_idx] = clf.predict_proba(sc.transform(_build_X(te_idx, med)))[:, 1]

    full_med = float(np.nanmedian(vcdr_raw[val_idx]))
    sc_full = StandardScaler()
    clf_full = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    clf_full.fit(sc_full.fit_transform(_build_X(val_idx, full_med)), y_val)
    non_val = np.where(~val_mask)[0]
    probs[non_val] = clf_full.predict_proba(sc_full.transform(_build_X(non_val, full_med)))[:, 1]

    thr_oof = youden_threshold(y_val, probs[val_idx])
    return probs, clf_full.coef_[0], float(thr_oof)


def fit_oof_unet_meta(
    p_cols: list[np.ndarray],
    bm_matrix: np.ndarray,
    y: np.ndarray,
    val_mask: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    val_idx = np.where(val_mask)[0]
    y_val = y[val_idx]
    probs = np.zeros(len(y), dtype=np.float64)
    X_logits = np.column_stack([logit_arr(c) for c in p_cols])

    def _build_X(indices: np.ndarray, meds: np.ndarray) -> np.ndarray:
        bm = bm_matrix[indices].copy()
        for j in range(bm.shape[1]):
            bad = ~np.isfinite(bm[:, j])
            if bad.any():
                bm[bad, j] = meds[j]
        return np.column_stack([X_logits[indices], bm])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(val_idx, y_val):
        tr_idx = val_idx[tr]
        te_idx = val_idx[te]
        meds = np.nanmedian(bm_matrix[tr_idx], axis=0)
        sc = StandardScaler()
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(sc.fit_transform(_build_X(tr_idx, meds)), y[tr_idx])
        probs[te_idx] = clf.predict_proba(sc.transform(_build_X(te_idx, meds)))[:, 1]

    full_meds = np.nanmedian(bm_matrix[val_idx], axis=0)
    sc_full = StandardScaler()
    clf_full = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    clf_full.fit(sc_full.fit_transform(_build_X(val_idx, full_meds)), y_val)
    non_val = np.where(~val_mask)[0]
    probs[non_val] = clf_full.predict_proba(sc_full.transform(_build_X(non_val, full_meds)))[:, 1]
    thr_oof = youden_threshold(y_val, probs[val_idx])
    return probs, float(thr_oof)


def cluster_indices(cluster_ids: np.ndarray) -> list[np.ndarray]:
    mapping: dict[str, list[int]] = {}
    for i, cid in enumerate(cluster_ids):
        mapping.setdefault(str(cid), []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in mapping.values()]


def cluster_bootstrap_metrics(
    y: np.ndarray,
    p: np.ndarray,
    thr: float,
    cids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    clusters = cluster_indices(cids)
    n_c = len(clusters)
    aucs, sens_l, spec_l, f1_l, ece_l = [], [], [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([clusters[c] for c in pick])
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue
        m = compute_metrics(yb, pb, thr)
        aucs.append(m["auc"])
        sens_l.append(m["sensitivity"])
        spec_l.append(m["specificity"])
        f1_l.append(m["f1"])
        ece_l.append(ece(yb, pb))

    def _ci(arr: list[float]) -> tuple[float, float]:
        a = np.asarray(arr, dtype=np.float64)
        return round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)

    return {
        "auc_ci": _ci(aucs),
        "sens_ci": _ci(sens_l),
        "spec_ci": _ci(spec_l),
        "f1_ci": _ci(f1_l),
        "ece_ci": _ci(ece_l),
    }


def paired_cluster_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    thr_a: float,
    thr_b: float,
    cids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired cluster bootstrap for Metric(a) - Metric(b)."""
    rng = np.random.default_rng(seed)
    clusters = cluster_indices(cids)
    n_c = len(clusters)

    ma = compute_metrics(y, p_a, thr_a)
    mb = compute_metrics(y, p_b, thr_b)
    ea = ece(y, p_a)
    eb = ece(y, p_b)
    d_auc = ma["auc"] - mb["auc"]
    d_f1 = ma["f1"] - mb["f1"]
    d_ece = ea - eb

    ds_auc, ds_f1, ds_ece = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([clusters[c] for c in pick])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        m_a = compute_metrics(yb, p_a[idx], thr_a)
        m_b = compute_metrics(yb, p_b[idx], thr_b)
        ds_auc.append(m_a["auc"] - m_b["auc"])
        ds_f1.append(m_a["f1"] - m_b["f1"])
        ds_ece.append(ece(yb, p_a[idx]) - ece(yb, p_b[idx]))

    def _stats(arr: list[float]) -> tuple[float, float, float]:
        a = np.asarray(arr, dtype=np.float64)
        p_two = float(min(1.0, 2.0 * min((a <= 0).mean(), (a >= 0).mean())))
        return round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4), round(p_two, 4)

    auc_lo, auc_hi, auc_p = _stats(ds_auc)
    f1_lo, f1_hi, f1_p = _stats(ds_f1)
    ece_lo, ece_hi, ece_p = _stats(ds_ece)
    return {
        "auc_a": round(ma["auc"], 4),
        "auc_b": round(mb["auc"], 4),
        "delta_auc": round(d_auc, 4),
        "delta_auc_ci95": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
        "p_auc": auc_p,
        "delta_f1": round(d_f1, 4),
        "delta_f1_ci95": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
        "p_f1": f1_p,
        "delta_ece": round(d_ece, 4),
        "delta_ece_ci95": f"[{ece_lo:.4f}, {ece_hi:.4f}]",
        "p_ece": ece_p,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(config.OUTPUT_DIR / "splits_with_eyepacs.csv")
    roi_boxes = pd.read_csv(config.OUTPUT_DIR / "roi_boxes_eyepacs.csv")
    yv_df = pd.read_csv(config.OUTPUT_DIR / "yolo_vcdr_val_ext.csv")
    unet_df = pd.read_csv(config.OUTPUT_DIR / "unet_biomarkers_val_ext.csv")
    gt_vcdr_df = pd.read_csv(config.OUTPUT_DIR / "tables" / "vcdr_diagnostic.csv").set_index("source")

    # Build cluster ID per row (patient_id where available, else image name)
    pid_map = dict(zip(sp["name"], sp["patient_id"]))

    df_base, thr_base = load_preds("resnet50_s384_seed42", tta=False)
    df_full_b, thr_full_b = load_preds("resnet50_s384_seed42_eyepacs", tta=False)
    df_full_t, thr_full_t = load_preds("resnet50_s384_seed42_eyepacs", tta=True)
    df_roi1_b, thr_roi1_b = load_preds("resnet50_s224_seed42_roi_eyepacs", tta=False)
    df_roi1_t, thr_roi1_t = load_preds("resnet50_s224_seed42_roi_eyepacs", tta=True)
    df_roi2_b, thr_roi2_b = load_preds("convnext_tiny_s224_seed42_roi_eyepacs", tta=False)
    df_roi2_t, thr_roi2_t = load_preds("convnext_tiny_s224_seed42_roi_eyepacs", tta=True)
    df_roi3_t, thr_roi3_t = load_preds("swin_tiny_s224_seed42_roi_plus", tta=True)

    for d in (df_full_b, df_full_t, df_roi1_b, df_roi1_t, df_roi2_b, df_roi2_t, df_roi3_t):
        assert (df_base["name"] == d["name"]).all()

    df = df_base[["name", "source", "split", "label"]].copy()
    df["cluster_id"] = [
        pid_map[n] if pd.notna(pid_map.get(n)) and str(pid_map.get(n)).strip() else n for n in df["name"]
    ]
    df = df.merge(yv_df[["name", "yolo_vcdr"]], on="name", how="left")
    bm_cols = ["unet_vcdr", "unet_hcdr", "unet_area_cdr", "unet_inf_rim", "unet_isnt_ratio"]
    df = df.merge(unet_df[["name", *bm_cols]], on="name", how="left")

    df["p_base"] = calibrate_prob(df_base["prob"].values, thr_base)
    df["p_full_base"] = calibrate_prob(df_full_b["prob"].values, thr_full_b)
    df["p_full_tta"] = calibrate_prob(df_full_t["prob"].values, thr_full_t)
    df["p_roi1_base"] = calibrate_prob(df_roi1_b["prob"].values, thr_roi1_b)
    df["p_roi1_tta"] = calibrate_prob(df_roi1_t["prob"].values, thr_roi1_t)
    df["p_roi2_base"] = calibrate_prob(df_roi2_b["prob"].values, thr_roi2_b)
    df["p_roi2_tta"] = calibrate_prob(df_roi2_t["prob"].values, thr_roi2_t)
    df["p_roi3_tta"] = calibrate_prob(df_roi3_t["prob"].values, thr_roi3_t)

    df["p_ens3_base"] = (df["p_full_base"] + df["p_roi1_base"] + df["p_roi2_base"]) / 3.0
    df["p_ens3_tta"] = (df["p_full_tta"] + df["p_roi1_tta"] + df["p_roi2_tta"]) / 3.0
    df["p_grand4_tta"] = (df["p_full_tta"] + df["p_roi1_tta"] + df["p_roi2_tta"] + df["p_roi3_tta"]) / 4.0

    val_mask = (df["split"] == "val").values
    y = df["label"].values
    vcdr_arr = df["yolo_vcdr"].values

    # Point 5: Strict 5-fold stratified OOF for Ensemble-3 + YOLOv8s vCDR (base and TTA)
    p_ens3_vcdr_oof_base, coef_base, thr_vcdr_oof_base = fit_oof_vcdr_meta(
        [df["p_full_base"].values, df["p_roi1_base"].values, df["p_roi2_base"].values],
        vcdr_arr,
        y,
        val_mask,
    )
    p_ens3_vcdr_oof_tta, coef_tta, thr_vcdr_oof_tta = fit_oof_vcdr_meta(
        [df["p_full_tta"].values, df["p_roi1_tta"].values, df["p_roi2_tta"].values],
        vcdr_arr,
        y,
        val_mask,
    )
    df["p_ens3_vcdr_oof_base"] = p_ens3_vcdr_oof_base
    df["p_ens3_vcdr_oof_tta"] = p_ens3_vcdr_oof_tta

    # Grand Ensemble-4 + U-Net 5BM (5-fold OOF)
    bm_mat = df[bm_cols].to_numpy(dtype=np.float64)
    p_grand4_unet_oof, thr_grand4_unet = fit_oof_unet_meta(
        [df["p_full_tta"].values, df["p_roi1_tta"].values, df["p_roi2_tta"].values, df["p_roi3_tta"].values],
        bm_mat,
        y,
        val_mask,
    )
    df["p_grand4_unet_oof"] = p_grand4_unet_oof

    # Save Table 4: YOLOv8s ROI coverage across 13 sources + raw YOLOv8s vCDR AUC with cluster bootstrap CIs
    active_roi = roi_boxes[roi_boxes["split"] != "excluded"]
    t4_rows = []
    cohort_defs = [
        ("val (internal)", df["split"] == "val", active_roi[active_roi["split"] == "val"]),
        ("REFUGE1", df["source"] == "REFUGE1", active_roi[active_roi["source"] == "REFUGE1"]),
        ("ORIGA", df["source"] == "ORIGA", active_roi[active_roi["source"] == "ORIGA"]),
        ("DRISHTI", df["source"] == "DRISHTI", active_roi[active_roi["source"] == "DRISHTI"]),
        (
            "External Primary (w/o PAPILA, G1020)",
            df["source"].isin(["REFUGE1", "ORIGA", "DRISHTI"]),
            active_roi[active_roi["source"].isin(["REFUGE1", "ORIGA", "DRISHTI"])],
        ),
        ("PAPILA (ext sensitivity)", df["source"] == "PAPILA", active_roi[active_roi["source"] == "PAPILA"]),
        (
            "External Clean (w/o G1020, incl. PAPILA)",
            df["source"].isin(["REFUGE1", "ORIGA", "PAPILA", "DRISHTI"]),
            active_roi[active_roi["source"].isin(["REFUGE1", "ORIGA", "PAPILA", "DRISHTI"])],
        ),
        ("G1020 (label audit)", df["source"] == "G1020", active_roi[active_roi["source"] == "G1020"]),
    ]
    for cname, m_df, r_df in cohort_defs:
        sub = df[m_df & df["yolo_vcdr"].notna()]
        auc_raw = float(roc_auc_score(sub["label"], sub["yolo_vcdr"]))
        rng = np.random.default_rng(0)
        cls_list = cluster_indices(sub["cluster_id"].values)
        n_c = len(cls_list)
        boot_aucs = []
        for _ in range(2000):
            pk = rng.integers(0, n_c, size=n_c)
            ix = np.concatenate([cls_list[c] for c in pk])
            yb = sub["label"].values[ix]
            if len(np.unique(yb)) < 2:
                continue
            boot_aucs.append(float(roc_auc_score(yb, sub["yolo_vcdr"].values[ix])))
        lo, hi = np.percentile(boot_aucs, [2.5, 97.5])
        gt_auc = float(gt_vcdr_df.loc[cname, "auc"]) if cname in gt_vcdr_df.index else (
            float(gt_vcdr_df.loc["PAPILA", "auc"]) if cname.startswith("PAPILA") else (
                float(gt_vcdr_df.loc["G1020", "auc"]) if cname.startswith("G1020") else np.nan
            )
        )
        t4_rows.append(
            {
                "cohort": cname,
                "n_images": int(len(r_df)),
                "roi_detected_n": int(r_df["detected"].sum()),
                "roi_detected_pct": round(float(r_df["detected"].mean() * 100.0), 2),
                "vcdr_valid_n": int(len(sub)),
                "vcdr_valid_pct": round(float(len(sub) / max(1, m_df.sum()) * 100.0), 2),
                "yolo_vcdr_auc": round(auc_raw, 4),
                "yolo_vcdr_auc_ci95": f"[{lo:.4f}, {hi:.4f}]",
                "gt_mask_vcdr_auc": round(gt_auc, 4) if np.isfinite(gt_auc) else np.nan,
            }
        )
    # Also add train-only ROI coverage row
    tr_roi = active_roi[active_roi["split"] == "train"]
    t4_rows.insert(
        0,
        {
            "cohort": "train (8 sources incl. EyePACS)",
            "n_images": int(len(tr_roi)),
            "roi_detected_n": int(tr_roi["detected"].sum()),
            "roi_detected_pct": round(float(tr_roi["detected"].mean() * 100.0), 2),
            "vcdr_valid_n": np.nan,
            "vcdr_valid_pct": np.nan,
            "yolo_vcdr_auc": np.nan,
            "yolo_vcdr_auc_ci95": "",
            "gt_mask_vcdr_auc": np.nan,
        },
    )
    t4_rows.append(
        {
            "cohort": "TOTAL ACTIVE (13 sources)",
            "n_images": int(len(active_roi)),
            "roi_detected_n": int(active_roi["detected"].sum()),
            "roi_detected_pct": round(float(active_roi["detected"].mean() * 100.0), 2),
            "vcdr_valid_n": int(df["yolo_vcdr"].notna().sum()),
            "vcdr_valid_pct": round(float(df["yolo_vcdr"].notna().mean() * 100.0), 2),
            "yolo_vcdr_auc": np.nan,
            "yolo_vcdr_auc_ci95": "",
            "gt_mask_vcdr_auc": np.nan,
        }
    )
    t4_df = pd.DataFrame(t4_rows)
    t4_df.to_csv(OUT_DIR / "table4_yolo_coverage_vcdr.csv", index=False)

    # Save Table 5: Full classification table with External Primary (w/o PAPILA, G1020) and patient-cluster CIs
    model_specs = [
        ("Full ResNet-50 (384, base)", "p_base", 0.50),
        ("Full ResNet-50 (384, +EyePACS, base)", "p_full_base", 0.50),
        ("Full ResNet-50 (384, +EyePACS, TTA)", "p_full_tta", 0.50),
        ("YOLOv8s ROI ResNet-50 (224, base)", "p_roi1_base", 0.50),
        ("YOLOv8s ROI ResNet-50 (224, TTA)", "p_roi1_tta", 0.50),
        ("YOLOv8s ROI ConvNeXt-Tiny (224, base)", "p_roi2_base", 0.50),
        ("YOLOv8s ROI ConvNeXt-Tiny (224, TTA)", "p_roi2_tta", 0.50),
        ("YOLOv8s ROI Swin-Tiny (224, ROI-Plus, TTA)", "p_roi3_tta", 0.50),
        ("Ensemble-3 (base, w/o vCDR)", "p_ens3_base", 0.50),
        ("Ensemble-3 + YOLOv8s vCDR (OOF, base)", "p_ens3_vcdr_oof_base", thr_vcdr_oof_base),
        ("Ensemble-3 (TTA, w/o vCDR)", "p_ens3_tta", 0.50),
        ("Ensemble-3 + YOLOv8s vCDR (OOF, TTA)", "p_ens3_vcdr_oof_tta", thr_vcdr_oof_tta),
        ("Grand Ensemble-4 (TTA)", "p_grand4_tta", 0.50),
        ("Grand Ensemble-4 + U-Net 5BM (OOF)", "p_grand4_unet_oof", thr_grand4_unet),
    ]
    eval_groups = [
        ("val (internal)", df["split"] == "val"),
        ("External Primary (w/o PAPILA, G1020)", df["source"].isin(["REFUGE1", "ORIGA", "DRISHTI"])),
        ("REFUGE1", df["source"] == "REFUGE1"),
        ("ORIGA", df["source"] == "ORIGA"),
        ("DRISHTI", df["source"] == "DRISHTI"),
        ("PAPILA (ext sensitivity)", df["source"] == "PAPILA"),
        ("External Clean (w/o G1020, incl. PAPILA)", df["source"].isin(["REFUGE1", "ORIGA", "PAPILA", "DRISHTI"])),
        ("G1020 (label audit)", df["source"] == "G1020"),
        ("External All (5 cohorts)", df["split"] == "external"),
    ]
    t5_rows = []
    for mlabel, col, thr in model_specs:
        for gname, mask in eval_groups:
            d = df[mask]
            m = compute_metrics(d["label"].values, d[col].values, thr)
            e = ece(d["label"].values, d[col].values)
            cis = cluster_bootstrap_metrics(d["label"].values, d[col].values, thr, d["cluster_id"].values, n_boot=2000, seed=0)
            t5_rows.append(
                {
                    "model": mlabel,
                    "dataset": gname,
                    "n": int(m["n"]),
                    "glaucoma": int(d["label"].sum()),
                    "auc": round(m["auc"], 4),
                    "auc_ci95": f"[{cis['auc_ci'][0]:.4f}, {cis['auc_ci'][1]:.4f}]",
                    "sens": round(m["sensitivity"], 4),
                    "sens_ci95": f"[{cis['sens_ci'][0]:.4f}, {cis['sens_ci'][1]:.4f}]",
                    "spec": round(m["specificity"], 4),
                    "spec_ci95": f"[{cis['spec_ci'][0]:.4f}, {cis['spec_ci'][1]:.4f}]",
                    "f1": round(m["f1"], 4),
                    "f1_ci95": f"[{cis['f1_ci'][0]:.4f}, {cis['f1_ci'][1]:.4f}]",
                    "ece": round(e, 4),
                    "ece_ci95": f"[{cis['ece_ci'][0]:.4f}, {cis['ece_ci'][1]:.4f}]",
                }
            )
    t5_df = pd.DataFrame(t5_rows)
    t5_df.to_csv(OUT_DIR / "table5_classification_oof_primary.csv", index=False)

    # Save Table 6: Point 7 Paired cluster bootstrap (Full-Frame vs ROI-Crop on SAME ResNet-50 backbone + Ensemble)
    comparisons = [
        ("ROI ResNet-50 (224, TTA) vs Full ResNet-50 (384, +EyePACS, TTA)", "p_roi1_tta", 0.50, "p_full_tta", 0.50),
        ("ROI ResNet-50 (224, base) vs Full ResNet-50 (384, +EyePACS, base)", "p_roi1_base", 0.50, "p_full_base", 0.50),
        ("Grand Ensemble-4 (TTA) vs Full ResNet-50 (384, +EyePACS, TTA)", "p_grand4_tta", 0.50, "p_full_tta", 0.50),
        ("Grand Ensemble-4 (TTA) vs ROI ResNet-50 (224, TTA)", "p_grand4_tta", 0.50, "p_roi1_tta", 0.50),
        ("Ensemble-3 + YOLOv8s vCDR (OOF, TTA) vs Ensemble-3 (TTA)", "p_ens3_vcdr_oof_tta", thr_vcdr_oof_tta, "p_ens3_tta", 0.50),
        ("Ensemble-3 + YOLOv8s vCDR (OOF, base) vs Ensemble-3 (base)", "p_ens3_vcdr_oof_base", thr_vcdr_oof_base, "p_ens3_base", 0.50),
    ]
    comp_groups = [
        ("val (internal)", df["split"] == "val"),
        ("External Primary (w/o PAPILA, G1020)", df["source"].isin(["REFUGE1", "ORIGA", "DRISHTI"])),
        ("External Clean (w/o G1020, incl. PAPILA)", df["source"].isin(["REFUGE1", "ORIGA", "PAPILA", "DRISHTI"])),
        ("REFUGE1", df["source"] == "REFUGE1"),
        ("ORIGA", df["source"] == "ORIGA"),
        ("DRISHTI", df["source"] == "DRISHTI"),
        ("PAPILA", df["source"] == "PAPILA"),
    ]
    t6_rows = []
    for clabel, ca, ta, cb, tb in comparisons:
        for gname, mask in comp_groups:
            d = df[mask]
            res = paired_cluster_bootstrap(
                d["label"].values,
                d[ca].values,
                d[cb].values,
                ta,
                tb,
                d["cluster_id"].values,
                n_boot=2000,
                seed=0,
            )
            t6_rows.append({"comparison": clabel, "dataset": gname, "n": int(len(d)), **res})
    t6_df = pd.DataFrame(t6_rows)
    t6_df.to_csv(OUT_DIR / "table6_full_vs_roi_paired_bootstrap.csv", index=False)

    print("Saved Table 4, Table 5, Table 6 to", OUT_DIR)
    print(f"OOF vCDR (base) thr={thr_vcdr_oof_base:.4f}, coef={np.round(coef_base, 3)}")
    print(f"OOF vCDR (TTA)  thr={thr_vcdr_oof_tta:.4f}, coef={np.round(coef_tta, 3)}")
    print("\n=== Table 5 Pivot (AUC on val & External Primary & REFUGE1/ORIGA/DRISHTI/PAPILA) ===")
    piv = t5_df.pivot(index="model", columns="dataset", values="auc")[
        ["val (internal)", "External Primary (w/o PAPILA, G1020)", "REFUGE1", "ORIGA", "DRISHTI", "PAPILA (ext sensitivity)", "External Clean (w/o G1020, incl. PAPILA)", "G1020 (label audit)"]
    ]
    print(piv.to_string())
    print("\n=== Table 6 Key Paired Comparisons (External Primary N=1,551) ===")
    print(t6_df[t6_df["dataset"] == "External Primary (w/o PAPILA, G1020)"][["comparison", "auc_a", "auc_b", "delta_auc", "delta_auc_ci95", "p_auc", "delta_ece", "p_ece"]].to_string(index=False))


if __name__ == "__main__":
    main()
