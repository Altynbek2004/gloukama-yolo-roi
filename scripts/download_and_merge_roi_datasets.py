"""Download ACRIMA and RIM-ONE DL (ROI-cropped glaucoma datasets) and merge into train split.

Preserves all 20,257 rows of outputs/splits_with_eyepacs.csv and outputs/cache_224_roi_eyepacs.npy
verbatim (so val=1,156 and external=2,991 remain 100% identical) and appends new images strictly
with split='train' into outputs/splits_roi_plus.csv and outputs/cache_224_roi_plus.npy.
"""
from __future__ import annotations

import os
import subprocess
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
from tqdm import tqdm

import config
from src.data.cache import cache_path, preprocess

EXT_ROI_DIR = config.DATA_DIR / "external_roi_datasets"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_acrima() -> list[dict]:
    rows = []
    try:
        import kagglehub
        dl_path = Path(kagglehub.dataset_download("orvile/acrima-glaucoma-assessment-using-fundus-images"))
        print(f"[ACRIMA] Downloaded to: {dl_path}")
    except Exception as e:
        print(f"[ACRIMA] Download skipped ({e})")
        return rows

    seen_stems = set()
    for p in sorted(dl_path.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        stem = p.stem
        if stem in seen_stems:
            continue
        rel_parts = [pt.lower() for pt in p.relative_to(dl_path).parts[:-1]]
        label = None
        if any("glaucom" in pt for pt in rel_parts):
            label = 1
        elif any(pt in ("normal", "healthy", "non_glaucoma", "non-glaucoma") for pt in rel_parts):
            label = 0
        else:
            # ACRIMA naming convention: ImXXX_g_ACRIMA.jpg = glaucoma, ImXXX_ACRIMA.jpg = normal
            low = stem.lower()
            if "_g_" in low or low.endswith("_g") or "glaucoma" in low:
                label = 1
            elif "acrima" in low or "normal" in low:
                label = 0
        if label is None:
            continue
        seen_stems.add(stem)
        rows.append(
            {
                "name": f"ACRIMA_{stem}",
                "path": str(p),
                "label": int(label),
                "source": "ACRIMA",
                "eye": "",
                "patient_id": "",
                "split": "train",
            }
        )
    print(f"[ACRIMA] Collected {len(rows)} images (glaucoma={sum(r['label']==1 for r in rows)}, normal={sum(r['label']==0 for r in rows)})")
    return rows


def collect_rimone_dl() -> list[dict]:
    rows = []
    repo_dir = EXT_ROI_DIR / "rim-one-dl"
    dl_root = None

    try:
        import kagglehub
        dl_root = Path(kagglehub.dataset_download("deathtrooper/rim-one-dl"))
        print(f"[RIM-ONE DL] Downloaded via kagglehub: {dl_root}")
    except Exception as e1:
        print(f"[RIM-ONE DL] kagglehub skipped ({e1}), trying GitHub miag-ull/rim-one-dl...")
        try:
            EXT_ROI_DIR.mkdir(parents=True, exist_ok=True)
            if not repo_dir.exists():
                subprocess.run(
                    ["git", "clone", "--depth", "1", "https://github.com/miag-ull/rim-one-dl.git", str(repo_dir)],
                    check=True,
                    timeout=120,
                )
            dl_root = repo_dir
        except Exception as e2:
            print(f"[RIM-ONE DL] GitHub clone skipped ({e2})")
            return rows

    # Avoid counting both partitioned_by_hospital and partitioned_randomly duplicates by deduplicating on stem
    seen_stems = set()
    for p in sorted(dl_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        rel_parts = [pt.lower() for pt in p.relative_to(dl_root).parts[:-1]]
        # Skip segmentation mask folders if present
        if any("mask" in pt or "seg" in pt or "disc" in pt or "cup" in pt for pt in rel_parts):
            continue
        label = None
        if any("glaucom" in pt for pt in rel_parts):
            label = 1
        elif any(pt in ("normal", "healthy", "non_glaucoma", "non-glaucoma") for pt in rel_parts):
            label = 0
        if label is None:
            continue
        stem = p.stem
        if stem in seen_stems:
            continue
        seen_stems.add(stem)
        rows.append(
            {
                "name": f"RIMONE_{stem}",
                "path": str(p),
                "label": int(label),
                "source": "RIMONE_DL",
                "eye": "",
                "patient_id": "",
                "split": "train",
            }
        )
    print(f"[RIM-ONE DL] Collected {len(rows)} unique images (glaucoma={sum(r['label']==1 for r in rows)}, normal={sum(r['label']==0 for r in rows)})")
    return rows


def save_new_montage(new_df: pd.DataFrame, imgs: list[np.ndarray], out_path: Path) -> None:
    if not len(new_df):
        return
    sources = new_df["source"].unique().tolist()
    fig, axes = plt.subplots(len(sources), 4, figsize=(11, 3.0 * len(sources)), dpi=140)
    if len(sources) == 1:
        axes = np.expand_dims(axes, axis=0)
    rng = np.random.default_rng(42)
    for r_idx, src in enumerate(sources):
        idxs = new_df.index[new_df["source"] == src].to_numpy()
        picks = rng.choice(idxs, size=min(4, len(idxs)), replace=False)
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            if c_idx < len(picks):
                pos = int(picks[c_idx])
                lbl = "Glaucoma" if new_df.iloc[pos]["label"] == 1 else "Normal"
                ax.imshow(imgs[pos])
                ax.set_title(f"{src} | {lbl}\n{new_df.iloc[pos]['name'][:22]}", fontsize=8)
            ax.axis("off")
    plt.suptitle("New ROI-Cropped Training Datasets (224x224)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    base_splits_path = config.OUTPUT_DIR / "splits_with_eyepacs.csv"
    base_cache_path = cache_path(224, "plain", "roi_eyepacs")
    base_df = pd.read_csv(base_splits_path)
    base_arr = np.load(base_cache_path, mmap_mode="r")
    assert len(base_df) == base_arr.shape[0]

    new_rows = collect_acrima() + collect_rimone_dl()
    out_splits = config.OUTPUT_DIR / "splits_roi_plus.csv"
    out_cache = cache_path(224, "plain", "roi_plus")

    if not new_rows:
        print("No extra ROI datasets downloaded; mirroring splits_with_eyepacs into splits_roi_plus.")
        base_df.to_csv(out_splits, index=False)
        arr = np.lib.format.open_memmap(out_cache, mode="w+", dtype=np.uint8, shape=base_arr.shape)
        arr[:] = base_arr[:]
        arr.flush()
        return

    new_imgs = []
    valid_rows = []
    for r in tqdm(new_rows, desc="Preprocessing new ROI images"):
        try:
            im = preprocess(r["path"], 224, prep="plain")
            new_imgs.append(im)
            valid_rows.append(r)
        except Exception as e:
            print(f"Skipping unreadable image {r['path']}: {e}")

    new_df = pd.DataFrame(valid_rows)
    merged_df = pd.concat([base_df, new_df], ignore_index=True)
    merged_df.to_csv(out_splits, index=False)

    total_n = len(merged_df)
    arr = np.lib.format.open_memmap(out_cache, mode="w+", dtype=np.uint8, shape=(total_n, 224, 224, 3))
    n_base = len(base_df)
    for start in range(0, n_base, 2048):
        end = min(n_base, start + 2048)
        arr[start:end] = base_arr[start:end]
    for i, im in enumerate(new_imgs):
        arr[n_base + i] = im
    arr.flush()

    montage_path = config.OUTPUT_DIR / "figures" / "roi_plus_new_datasets_montage.jpg"
    save_new_montage(new_df.reset_index(drop=True), new_imgs, montage_path)
    print(f"Saved merged splits: {out_splits} ({total_n} rows; +{len(new_df)} new train images)")
    print(f"Saved merged cache : {out_cache} {arr.shape}")
    print(f"Saved montage      : {montage_path}")


if __name__ == "__main__":
    main()
