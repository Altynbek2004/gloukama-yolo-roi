"""Pre-process every used image once (crop black border -> square pad -> resize)
and store as a uint8 memmap so training does not decode large PNGs each epoch.

Run:  .venv/bin/python -m src.data.cache --size 224
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config


def preprocess(path: str, size: int, prep: str = "plain") -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray > 15)
    if len(ys) > 0:
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    out = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    if prep == "graham":
        # Ben Graham: subtract local average colour -> removes camera/illumination style
        valid = (cv2.cvtColor(out, cv2.COLOR_RGB2GRAY) > 10).astype(np.uint8)
        blur = cv2.GaussianBlur(out, (0, 0), size / 30)
        out = cv2.addWeighted(out, 4, blur, -4, 128)
        out = out * valid[..., None] + 128 * (1 - valid[..., None])
        out = out.astype(np.uint8)
    return out


def cache_path(size: int, prep: str = "plain", tag: str = ""):
    suffix = "" if prep == "plain" else f"_{prep}"
    tag_suffix = f"_{tag}" if tag else ""
    return config.OUTPUT_DIR / f"cache_{size}{suffix}{tag_suffix}.npy"


def _work(args):
    return preprocess(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--prep", default="plain", choices=["plain", "graham"])
    ap.add_argument("--splits", default=str(config.SPLITS_CSV))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    size, prep = args.size, args.prep
    df = pd.read_csv(args.splits)
    out_path = cache_path(size, prep, args.tag)
    arr = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.uint8, shape=(len(df), size, size, 3))
    with Pool() as pool:
        it = pool.imap(_work, [(p, size, prep) for p in df["path"]], chunksize=16)
        for i, im in enumerate(tqdm(it, total=len(df), mininterval=20)):
            arr[i] = im
    arr.flush()
    print("saved", out_path, arr.shape)


if __name__ == "__main__":
    main()
