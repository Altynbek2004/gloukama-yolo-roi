"""Phase 1: clean SMDG metadata, detect duplicates and create reproducible splits.

Run:  .venv/bin/python -m src.data.prepare_splits
Output: outputs/splits.csv with columns
    name, path, label, source, split (train|val|external|excluded), eye, patient_id
"""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config

# Longest prefixes first so that e.g. "G1020" is matched before "G".
PREFIXES = {
    "OIA": "OIA", "EyePACS": "EyePACS", "G1020": "G1020", "REFUGE1": "REFUGE1",
    "ORIGA": "ORIGA", "BEH": "BEH", "PAPILA": "PAPILA", "sjchoi86": "sjchoi86",
    "FIVES": "FIVES", "DRISHTI": "DRISHTI", "CRFO": "CRFO", "JSIEC": "JSIEC",
    "HRF": "HRF", "LES": "LES", "DR": "DR",
}


def get_source(name: str) -> str:
    for p in sorted(PREFIXES, key=len, reverse=True):
        if name.startswith(p):
            return PREFIXES[p]
    return "UNKNOWN"


def image_feature(path, size: int = 64) -> np.ndarray:
    """Zero-mean, L2-normalised grayscale thumbnail (cosine == correlation)."""
    with Image.open(path) as im:
        im = im.convert("L").resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32).ravel()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-8)


DUP_THRESHOLD = 0.999  # chosen empirically: 0.99 flags ordinary fundus similarity


def find_duplicates(feats: np.ndarray, protected: np.ndarray) -> set[int]:
    """Indices to drop. Of a duplicate pair keep the 'protected' (external-test)
    image; otherwise keep the earlier one."""
    dup = set()
    for i in tqdm(range(0, len(feats), 1000), desc="dedup"):
        S = feats[i:i + 1000] @ feats.T
        for r in range(S.shape[0]):
            a = i + r
            S[r, a] = -1
            for b in np.where(S[r] > DUP_THRESHOLD)[0]:
                if protected[a] and not protected[b]:
                    continue          # the other copy will be dropped
                if protected[b] and not protected[a]:
                    dup.add(a)
                elif b < a:
                    dup.add(a)
    return dup


def main():
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(config.METADATA_CSV)
    out = pd.DataFrame({
        "name": df["names"],
        "path": df["names"].map(lambda n: str(config.FUNDUS_DIR / f"{n}.png")),
        "label": df["types"].astype(int),
        "source": df["names"].map(get_source),
        "eye": df["eye"],
        "patient_id": df["patient_id"],
    })
    n0 = len(out)
    out = out[out["label"] >= 0].reset_index(drop=True)   # drop unknown (-1)
    print(f"dropped unknown labels: {n0 - len(out)}")

    exists = out["path"].map(lambda p: __import__("os").path.exists(p))
    print(f"missing files: {(~exists).sum()}")
    out = out[exists].reset_index(drop=True)

    # Duplicate detection (thumbnail correlation)
    feats = np.stack([image_feature(p) for p in tqdm(out["path"], desc="features")])
    protected = out["source"].isin(config.EXTERNAL_SOURCES).values
    dup_idx = find_duplicates(feats, protected)
    out["is_duplicate"] = out.index.isin(dup_idx)
    print(f"near-duplicates found: {out['is_duplicate'].sum()}")
    out = out[~out["is_duplicate"]].drop(columns="is_duplicate").reset_index(drop=True)

    out["split"] = "excluded"
    out.loc[out["source"].isin(config.EXTERNAL_SOURCES), "split"] = "external"
    train_mask = out["source"].isin(config.TRAIN_SOURCES)
    train_df = out[train_mask]
    strat = train_df["source"] + "_" + train_df["label"].astype(str)
    # sources with <2 samples in a stratum cannot be stratified; fall back to label
    counts = strat.value_counts()
    strat = strat.where(strat.map(counts) >= 2, train_df["label"].astype(str))
    tr_idx, va_idx = train_test_split(
        train_df.index, test_size=0.2, random_state=config.SEED, stratify=strat)
    out.loc[tr_idx, "split"] = "train"
    out.loc[va_idx, "split"] = "val"

    out.to_csv(config.SPLITS_CSV, index=False)
    print("\nSaved", config.SPLITS_CSV)
    print(pd.crosstab([out["split"], out["source"]], out["label"], margins=True))


if __name__ == "__main__":
    main()
