"""Set aside 400 official TRAINING items for every choice of stages 4 and 5.

They are not in the 600-item train split and not in validation. Every category keeps
its share. Each item's images are divided as in validation: half query, the rest gallery.

Run from the project root:
    python scripts/stage4_tuning_split.py
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.data import TUNING_FILE, load_full_training, load_metadata

ITEMS = 400


def main():
    if TUNING_FILE.exists():
        sys.exit("splits/stage4_tuning.csv already exists. It must not change after choices are made.")
    train_600 = {r["item_id"] for r in load_metadata("train")}
    images, category = defaultdict(list), {}
    for r in load_full_training():
        if r["item_id"] not in train_600:
            images[r["item_id"]].append(r["path"])
            category[r["item_id"]] = r["category"]
    by_category = defaultdict(list)
    for item in sorted(images):
        if len(images[item]) >= 2:  # needs one query and one gallery image
            by_category[category[item]].append(item)

    # Items per category: its share of 400, rounded down; the largest remainders get the rest.
    total = sum(map(len, by_category.values()))
    exact = {c: ITEMS * len(items) / total for c, items in by_category.items()}
    count = {c: int(v) for c, v in exact.items()}
    for c in sorted(exact, key=lambda c: count[c] - exact[c])[:ITEMS - sum(count.values())]:
        count[c] += 1

    rng = random.Random(42)
    rows = []
    for c in sorted(by_category):
        for item in rng.sample(by_category[c], count[c]):
            paths = sorted(images[item])
            rng.shuffle(paths)
            half = len(paths) // 2
            rows += [(p, "tune_query", item) for p in paths[:half]] + [(p, "tune_gallery", item) for p in paths[half:]]
    with open(TUNING_FILE, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["path", "split", "item_id"], *sorted(rows)])
    print(f"{len({r[2] for r in rows})} items, {dict(Counter(r[1] for r in rows))}")
    print("items per category:", {c: n for c, n in sorted(count.items())})


if __name__ == "__main__":
    main()
