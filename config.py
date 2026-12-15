"""Central configuration for the glaucoma XAI thesis project."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EXTERNAL_DIR = ROOT / "external"
OUTPUT_DIR = ROOT / "outputs"
METADATA_CSV = DATA_DIR / "metadata - standardized.csv"
SPLITS_CSV = OUTPUT_DIR / "splits.csv"

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4

FUNDUS_DIR = DATA_DIR / "full-fundus" / "full-fundus"

# Sources used for training / validation vs. external (cross-dataset) testing.
# EyePACS (3269) and DR (10) contain ONLY glaucoma images and JSIEC has only
# one class, so they are excluded to avoid source->label shortcut learning.
TRAIN_SOURCES = ["OIA", "BEH", "sjchoi86", "FIVES", "CRFO", "HRF", "LES"]
EXTERNAL_SOURCES = ["G1020", "REFUGE1", "ORIGA", "PAPILA", "DRISHTI"]
EXCLUDED_SOURCES = ["EyePACS", "DR", "JSIEC"]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
