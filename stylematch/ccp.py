"""CCP (Clothing Co-Parsing): photos with a label for every pixel."""
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
CCP = ROOT / "data" / "raw" / "ccp"
SPLIT_FILE = ROOT / "splits" / "ccp_split.csv"

# Agreed list. Skin, hair, shoes, hosiery (socks, stockings, tights) and accessories are not clothing.
CLOTHING = ("blazer", "blouse", "bodysuit", "bra", "cape", "cardigan", "coat", "dress", "hoodie",
            "intimate", "jacket", "jeans", "jumper", "leggings", "pants", "panties", "romper",
            "shirt", "shorts", "skirt", "suit", "sweater", "sweatshirt", "swimwear", "t-shirt",
            "top", "vest")


def label_names():
    return [str(x[0]) for x in loadmat(CCP / "label_list.mat")["label_list"][0]]


CLOTHING_NUMBERS = [label_names().index(name) for name in CLOTHING] if CCP.exists() else []


def labelled_images():
    return sorted(p.stem for p in (CCP / "annotations" / "pixel-level").glob("*.mat"))


def load_split(split):
    """Image names of one split: choose (300) or test (704)."""
    with open(SPLIT_FILE, newline="", encoding="utf-8") as f:
        return [row["image"] for row in csv.DictReader(f) if row["split"] == split]


def load_photo(name):
    return cv2.cvtColor(cv2.imread(str(CCP / "photos" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)


def load_targets(name):
    """Two true masks: (a) clothing only, (b) whole foreground = every label except null."""
    labels = loadmat(CCP / "annotations" / "pixel-level" / f"{name}.mat")["groundtruth"]
    return {"clothing": np.isin(labels, CLOTHING_NUMBERS), "foreground": labels > 0}


def iou_and_dice(mask, truth):
    both, sizes = np.logical_and(mask, truth).sum(), mask.sum() + truth.sum()
    if sizes == 0:
        return 1.0, 1.0
    return both / (sizes - both), 2 * both / sizes
