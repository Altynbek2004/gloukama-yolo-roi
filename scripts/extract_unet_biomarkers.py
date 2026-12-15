"""Step 4a: Extract 5 morphometric biomarkers from Lab 8 U-Net on all val + external images."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def extract_5_biomarkers(disc_mask: np.ndarray, cup_mask: np.ndarray) -> dict:
    yd, xd = np.where(disc_mask)
    yc, xc = np.where(cup_mask)
    if len(yd) == 0 or len(yc) == 0:
        return {
            "unet_vcdr": np.nan,
            "unet_hcdr": np.nan,
            "unet_area_cdr": np.nan,
            "unet_inf_rim": np.nan,
            "unet_isnt_ratio": np.nan,
        }
    disc_h = float(max(1, yd.max() - yd.min() + 1))
    disc_w = float(max(1, xd.max() - xd.min() + 1))
    cup_h = float(max(1, yc.max() - yc.min() + 1))
    cup_w = float(max(1, xc.max() - xc.min() + 1))

    vcdr = min(1.0, cup_h / disc_h)
    hcdr = min(1.0, cup_w / disc_w)
    area_cdr = min(1.0, float(len(yc)) / float(max(1, len(yd))))

    inf_rim = max(0.0, float(yd.max() - yc.max())) / disc_h
    sup_rim = max(0.0, float(yc.min() - yd.min())) / disc_h
    left_rim = max(0.0, float(xc.min() - xd.min())) / disc_w
    right_rim = max(0.0, float(xd.max() - xc.max())) / disc_w
    isnt_ratio = min(5.0, (inf_rim + sup_rim) / (left_rim + right_rim + 1e-4))

    return {
        "unet_vcdr": round(vcdr, 4),
        "unet_hcdr": round(hcdr, 4),
        "unet_area_cdr": round(area_cdr, 4),
        "unet_inf_rim": round(inf_rim, 4),
        "unet_isnt_ratio": round(isnt_ratio, 4),
    }


@torch.no_grad()
def main() -> None:
    ckpt_candidates = [
        config.ROOT / "weights" / "unet_r34_512_bcedice_aug_best.pt",
        config.ROOT / "segmentation" / "runs" / "unet" / "unet_r34_512_bcedice_aug" / "best.pt",
        config.ROOT / "Computer Vision" / "Lab8" / "runs" / "unet" / "unet_r34_512_bcedice_aug" / "best.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), ckpt_candidates[-1])
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = config.get_device()
    model = smp.Unet(
        encoder_name=ck.get("encoder_name", "resnet34"),
        encoder_weights=None,
        in_channels=3,
        classes=2,
    )
    model.load_state_dict(ck["state_dict"])
    model.eval().to(device)

    sp = pd.read_csv(config.OUTPUT_DIR / "splits_with_eyepacs.csv")
    sub = sp[sp["split"].isin(["val", "external"])].copy().reset_index(drop=True)
    print(f"Extracting U-Net biomarkers on {len(sub)} val+external images (device={device})...")

    rows = []
    batch_size = 16
    for start in tqdm(range(0, len(sub), batch_size), desc="U-Net 5 Biomarkers", mininterval=15):
        batch = sub.iloc[start : start + batch_size]
        imgs_t = []
        for p in batch["path"]:
            im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            if im.shape[:2] != (512, 512):
                im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_LINEAR)
            im_f = (im.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            imgs_t.append(torch.from_numpy(im_f.transpose(2, 0, 1)))
        x = torch.stack(imgs_t, dim=0).to(device)
        probs = torch.sigmoid(model(x)).detach().cpu().numpy()

        for (_, r), pr in zip(batch.iterrows(), probs):
            bm = extract_5_biomarkers(pr[0] >= 0.5, pr[1] >= 0.5)
            rows.append(
                {
                    "name": r["name"],
                    "source": r["source"],
                    "split": r["split"],
                    "label": int(r["label"]),
                    **bm,
                }
            )

    out_df = pd.DataFrame(rows)
    out_csv = config.OUTPUT_DIR / "unet_biomarkers_val_ext.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv} (valid vCDR: {out_df['unet_vcdr'].notna().sum()}/{len(out_df)})")

    print("\nPer-source U-Net vCDR diagnostic AUC:")
    for src, g in out_df.groupby("source"):
        g2 = g.dropna(subset=["unet_vcdr"])
        if len(g2) > 10 and g2["label"].nunique() == 2:
            auc = roc_auc_score(g2["label"], g2["unet_vcdr"])
            print(f"  {src:10s}: n={len(g2):4d} | unet_vCDR_AUC={auc:.3f}")


if __name__ == "__main__":
    main()
