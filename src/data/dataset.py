"""PyTorch Dataset over the cached, pre-processed fundus images."""
import albumentations as A
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config
from src.data.cache import cache_path

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_transforms(train: bool):
    norm = A.Normalize(mean=MEAN, std=STD)
    if not train:
        return A.Compose([norm])
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, border_mode=0, p=0.6),
        A.CLAHE(clip_limit=2.0, p=0.25),
        A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
        A.HueSaturationValue(5, 15, 10, p=0.3),
        norm,
    ])


class FundusDataset(Dataset):
    def __init__(self, splits, size: int = config.IMG_SIZE, train: bool = False,
                 prep: str = "plain", splits_csv=None, tag: str = ""):
        df = pd.read_csv(splits_csv or config.SPLITS_CSV)
        df["row"] = np.arange(len(df))
        splits = [splits] if isinstance(splits, str) else splits
        self.df = df[df["split"].isin(splits)].reset_index(drop=True)
        self.size = size
        self.prep = prep
        self.tag = tag
        self.tf = get_transforms(train)
        self._arr = None

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self._arr is None:  # open lazily so DataLoader workers get own handle
            self._arr = np.load(cache_path(self.size, self.prep, self.tag), mmap_mode="r")
        row = self.df.iloc[i]
        img = np.array(self._arr[int(row["row"])])
        img = self.tf(image=img)["image"]
        x = torch.from_numpy(img.transpose(2, 0, 1)).float()
        return x, torch.tensor(float(row["label"]))
