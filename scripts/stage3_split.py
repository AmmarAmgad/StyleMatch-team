"""Split the 1,004 CCP photos with pixel labels once: 300 for choosing settings, 704 for the test.

Run from the project root:
    python scripts/stage3_split.py
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.ccp import SPLIT_FILE, labelled_images


def main():
    if SPLIT_FILE.exists():
        sys.exit("splits/ccp_split.csv already exists. It must not change after settings are chosen.")
    names = labelled_images()
    assert len(names) == 1004
    chosen = set(random.Random(42).sample(names, 300))
    with open(SPLIT_FILE, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", "split"], *([n, "choose" if n in chosen else "test"] for n in names)])
    print(f"choose {len(chosen)}, test {len(names) - len(chosen)}")


if __name__ == "__main__":
    main()
