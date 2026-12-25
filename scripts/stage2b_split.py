"""Split the 170 Penn-Fudan images once: 90 train, 30 validation, 50 test.

The split is by original image, before any window is cut, and keeps the ratio of
Penn (96) to Fudan (74) images.

Run from the project root:
    python scripts/stage2b_split.py
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.person import PENN, SPLIT_FILE, load_boxes

SIZES = {"PennPed": (51, 17, 28), "FudanPed": (39, 13, 22)}  # train, val, test


def main():
    if SPLIT_FILE.exists():
        sys.exit("splits/pennfudan_split.csv already exists. It must not change after training.")
    rng = random.Random(42)
    rows = []
    for source, sizes in SIZES.items():
        names = sorted(p.stem for p in (PENN / "PNGImages").glob(f"{source}*.png"))
        assert len(names) == sum(sizes)
        rng.shuffle(names)
        labels = [s for s, n in zip(("train", "val", "test"), sizes) for _ in range(n)]
        rows += zip(names, labels)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    with open(SPLIT_FILE, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", "split"], *sorted(rows)])
    for split in ("train", "val", "test"):
        names = [n for n, s in rows if s == split]
        print(f"{split:5} {len(names):3} images, {sum(len(load_boxes(n)) for n in names):3} people")


if __name__ == "__main__":
    main()
