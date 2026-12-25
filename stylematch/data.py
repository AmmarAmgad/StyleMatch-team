"""Load the development data (official training items only)."""
import csv
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
SUBSET = ROOT / "data" / "subset"
INSHOP = ROOT / "data" / "raw" / "inshop"
TUNING_FILE = ROOT / "splits" / "stage4_tuning.csv"
SPLITS = ("train", "val_query", "val_gallery")


def load_metadata(split):
    """One dict per image of the split: path, item_id, variant, gender, category, box."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    records = []
    with open(SUBSET / "metadata.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                records.append({
                    "path": row["path"],
                    "item_id": row["item_id"],
                    "variant": Path(row["path"]).name[:2],  # colour variant: 02_1_front.jpg -> 02
                    "gender": row["gender"],
                    "category": row["category"],
                    "box": tuple(int(row[k]) for k in ("x1", "y1", "x2", "y2")),
                })
    return records


def read_list(name):
    """Data rows of an official annotation file (line 1 = count, line 2 = header)."""
    with open(INSHOP / name, encoding="utf-8") as f:
        next(f), next(f)
        return [line.split() for line in f if line.strip()]


def load_full_training():
    """The full development-training set, read from data/raw/inshop.

    All official TRAINING items except the 400 validation items and the items
    filed under two categories. Official query/gallery items never enter it.
    """
    validation = {r["item_id"] for split in ("val_query", "val_gallery") for r in load_metadata(split)}
    partition = read_list("list_eval_partition.txt")
    official_test = {item for _, item, split in partition if split != "train"}
    boxes = {row[0]: tuple(int(v) for v in row[3:7]) for row in read_list("list_bbox_inshop.txt")}

    records, categories = [], defaultdict(set)
    for path, item, split in partition:
        if split == "train" and item not in validation:
            _, gender, category, _, name = path.split("/")
            categories[item].add((gender, category))
            records.append({"path": path, "folder": INSHOP, "item_id": item, "variant": name[:2],
                            "gender": gender, "category": category, "box": boxes[path]})
    records = [r for r in records if len(categories[r["item_id"]]) == 1]

    items = {r["item_id"] for r in records}
    assert not items & validation, "a validation item is in the training set"
    assert not items & official_test, "an official query/gallery item is in the training set"
    return records


def load_tuning():
    """The 400 tuning items (official training items): query records and gallery records."""
    with open(TUNING_FILE, newline="", encoding="utf-8") as f:
        split_of = {row["path"]: row["split"] for row in csv.DictReader(f)}
    records = [r for r in load_full_training() if r["path"] in split_of]
    return tuple([r for r in records if split_of[r["path"]] == s] for s in ("tune_query", "tune_gallery"))


def load_vocabulary_data():
    """Official training images whose items are in neither the tuning nor the validation set."""
    tuning = {r["item_id"] for part in load_tuning() for r in part}
    validation = {r["item_id"] for split in ("val_query", "val_gallery") for r in load_metadata(split)}
    records = [r for r in load_full_training() if r["item_id"] not in tuning]
    items = {r["item_id"] for r in records}
    assert not items & tuning, "a tuning item is in the vocabulary data"
    assert not items & validation, "a validation item is in the vocabulary data"
    return records


def load_image(record):
    """The full image as an RGB array (height, width, 3)."""
    image = cv2.imread(str(record.get("folder", SUBSET) / record["path"]))
    if image is None:
        raise FileNotFoundError(f"cannot read {record['path']}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def photo_file(path):
    """The file of a stored photo: "img/..." is in data/raw/inshop, all others are in data/subset."""
    return (INSHOP if path.startswith("img/") else SUBSET) / path
