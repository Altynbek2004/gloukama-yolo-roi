"""Build an extended, leakage-free splits table adding balanced EyePACS-AIROGS-light-V2 (NRG + RG).

Keeps all existing rows of outputs/splits.csv intact (same val=1,156 and external=2,991),
runs perceptual deduplication (ZNCC > 0.999) against existing train/val/external and internally,
and appends clean EyePACS_AIROGS Normal (NRG) and Glaucoma (RG) images to split='train'.

Run:
    .venv/bin/python scripts/prepare_splits_with_eyepacs.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.data.prepare_splits import DUP_THRESHOLD, image_feature

EYEPACS_ROOT = config.DATA_DIR / "eyepacs_airogs_v2" / "eyepac-light-v2-512-jpg"
OUT_SPLITS = config.OUTPUT_DIR / "splits_with_eyepacs.csv"


def collect_eyepacs_rows() -> pd.DataFrame:
    rows = []
    for subset in ("train", "validation", "test"):
        for cls_dir, label in (("NRG", 0), ("RG", 1)):
            folder = EYEPACS_ROOT / subset / cls_dir
            if not folder.exists():
                continue
            for img_path in sorted(folder.iterdir()):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                rows.append({
                    "name": f"EyePACS_AIROGS-{subset}-{cls_dir}-{img_path.stem}",
                    "path": str(img_path),
                    "label": label,
                    "source": "EyePACS_AIROGS",
                    "eye": np.nan,
                    "patient_id": np.nan,
                    "split": "train",
                })
    return pd.DataFrame(rows)


def main():
    base_df = pd.read_csv(config.SPLITS_CSV)
    new_df = collect_eyepacs_rows()
    print(f"[*] Existing splits.csv rows: {len(base_df)}")
    print(f"[*] Collected EyePACS_AIROGS candidate rows: {len(new_df)} "
          f"(NRG={(new_df['label'] == 0).sum()}, RG={(new_df['label'] == 1).sum()})")

    # Reference set: active rows from base_df (train, val, external) so we never leak
    # into val/external or duplicate existing training images.
    ref_mask = base_df["split"].isin(["train", "val", "external"]).values
    ref_df = base_df[ref_mask].reset_index(drop=True)

    print("[*] Computing 64x64 perceptual thumbnails for existing active images...")
    ref_feats = np.stack([image_feature(p) for p in tqdm(ref_df["path"], desc="ref_feats")])

    print("[*] Computing 64x64 perceptual thumbnails for EyePACS_AIROGS images...")
    new_feats = np.stack([image_feature(p) for p in tqdm(new_df["path"], desc="new_feats")])

    # 1. Cross-check new images against existing active images (train/val/external)
    drop_new = np.zeros(len(new_df), dtype=bool)
    dup_vs_ref = 0
    for i in range(0, len(new_feats), 1000):
        sim = new_feats[i:i + 1000] @ ref_feats.T
        hits = (sim > DUP_THRESHOLD).any(axis=1)
        drop_new[i:i + 1000] |= hits
        dup_vs_ref += int(hits.sum())
    print(f"[*] EyePACS_AIROGS duplicates vs existing train/val/external: {dup_vs_ref}")

    # 2. Internal deduplication within EyePACS_AIROGS itself (keep first occurrence)
    dup_internal = 0
    for i in range(0, len(new_feats), 1000):
        sim = new_feats[i:i + 1000] @ new_feats.T
        for r in range(sim.shape[0]):
            a = i + r
            if drop_new[a]:
                continue
            sim[r, a] = -1.0
            earlier_matches = [b for b in np.where(sim[r] > DUP_THRESHOLD)[0] if b < a and not drop_new[b]]
            if earlier_matches:
                drop_new[a] = True
                dup_internal += 1
    print(f"[*] EyePACS_AIROGS internal duplicates dropped: {dup_internal}")

    clean_new_df = new_df[~drop_new].reset_index(drop=True)
    print(f"[*] Clean EyePACS_AIROGS added to train: {len(clean_new_df)} "
          f"(NRG={(clean_new_df['label'] == 0).sum()}, RG={(clean_new_df['label'] == 1).sum()})")

    combined = pd.concat([base_df, clean_new_df], ignore_index=True)
    combined.to_csv(OUT_SPLITS, index=False)
    print(f"\n[✓] Saved {OUT_SPLITS} (total rows: {len(combined)})")
    print("\nSummary by split & label:")
    print(pd.crosstab(combined["split"], combined["label"], margins=True))
    print("\nTrain breakdown by source & label:")
    tr = combined[combined["split"] == "train"]
    print(pd.crosstab(tr["source"], tr["label"], margins=True))


if __name__ == "__main__":
    main()
