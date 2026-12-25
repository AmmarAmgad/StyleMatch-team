"""Check data/subset/metadata.csv against the actual images. Read-only.

Run from the project root:
    python scripts/check_subset.py

Exits with code 1 if anything unexpected is found. It never fixes anything.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SUBSET = ROOT / "data" / "subset"
PARTITION = ROOT / "data" / "raw" / "inshop" / "list_eval_partition.txt"
EXPECTED = {"train": (600, 4098), "val_query": (400, 1262), "val_gallery": (400, 1406)}


def main():
    problems = []
    with open(SUBSET / "metadata.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 1. Counts
    items, images = defaultdict(set), Counter()
    for r in rows:
        items[r["split"]].add(r["item_id"])
        images[r["split"]] += 1
    for split, expected in EXPECTED.items():
        found = (len(items[split]), images[split])
        print(f"{split:12} {found[0]:4} items {found[1]:5} images")
        if found != expected:
            problems.append(f"{split}: expected {expected}, found {found}")
    if set(items) != set(EXPECTED):
        problems.append(f"unexpected split names: {sorted(set(items) - set(EXPECTED))}")

    # 2. Items: both validation sides present, nothing shared with train
    one_sided = items["val_query"] ^ items["val_gallery"]
    shared = items["train"] & (items["val_query"] | items["val_gallery"])
    print(f"validation items missing on one side: {len(one_sided)}")
    print(f"items shared by train and validation: {len(shared)}")
    problems += [f"only on one validation side: {i}" for i in sorted(one_sided)]
    problems += [f"in both train and validation: {i}" for i in sorted(shared)]

    # 3. Every item is an official TRAINING item (test-set rule)
    with open(PARTITION, encoding="utf-8") as f:
        official_train = {p[1] for p in (line.split() for line in f) if len(p) == 3 and p[2] == "train"}
    not_train = set().union(*items.values()) - official_train
    print(f"items that are not official training items: {len(not_train)}")
    problems += [f"not an official training item: {i}" for i in sorted(not_train)]

    # 4. Paths: no repeats, metadata and disk agree
    paths = [r["path"] for r in rows]
    repeated = [p for p, n in Counter(paths).items() if n > 1]
    on_disk = {p.relative_to(SUBSET).as_posix() for p in SUBSET.rglob("*.jpg")}
    missing, extra = set(paths) - on_disk, on_disk - set(paths)
    print(f"repeated paths: {len(repeated)}, missing images: {len(missing)}, images not in metadata: {len(extra)}")
    problems += [f"repeated path: {p}" for p in repeated]
    problems += [f"missing image: {p}" for p in sorted(missing)]
    problems += [f"not in metadata: {p}" for p in sorted(extra)]

    # 5. Every image decodes, and its box lies inside its real size
    corrupted = outside = 0
    for r in rows:
        if r["path"] in missing:
            continue
        try:
            with Image.open(SUBSET / r["path"]) as im:
                im.load()
                width, height = im.size
        except Exception as error:
            corrupted += 1
            problems.append(f"corrupted image: {r['path']}: {error}")
            continue
        x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            outside += 1
            problems.append(f"bad box ({x1},{y1},{x2},{y2}) in {width}x{height} image: {r['path']}")
    print(f"corrupted images: {corrupted}, boxes empty or outside the image: {outside}")

    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        print("\n".join("  " + p for p in problems))
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
