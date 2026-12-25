"""Organise the datasets and build the development subset.

Run from the project root, with exactly these numbers (all results in README.md use them):
    python scripts/prepare_data.py --check --items 1000 --val-items 400

1. Moves the datasets into data/raw/ (moved, never deleted):
     data/raw/inshop/     img/ and list_*.txt
     data/raw/ccp/        clothing-co-parsing-master
     data/raw/pennfudan/  PennFudanPed
2. With --check: compares file names with the annotations and opens every image.
3. Copies 1000 official TRAINING items into data/subset/ and writes metadata.csv:
     train/        600 items, 4098 images
     val_query/    400 other items, half of their images (1262)
     val_gallery/  the same 400 items, the other half (1406)

Without the two numbers the script builds the first, smaller version (300 items, 50 of them
for validation), which is no longer used. An existing data/subset/ is never changed.
Official query/gallery (test) items are never copied into the subset.
"""
import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
INSHOP, CCP, PENN = RAW / "inshop", RAW / "ccp", RAW / "pennfudan"
SUBSET = ROOT / "data" / "subset"

MOVES = {
    "img": INSHOP / "img",
    "list_eval_partition.txt": INSHOP / "list_eval_partition.txt",
    "list_bbox_inshop.txt": INSHOP / "list_bbox_inshop.txt",
    "list_item_inshop.txt": INSHOP / "list_item_inshop.txt",
    "list_landmarks_inshop.txt": INSHOP / "list_landmarks_inshop.txt",
    "clothing-co-parsing-master": CCP,
    "PennFudanPed": PENN,
}


def organise():
    INSHOP.mkdir(parents=True, exist_ok=True)
    for name, target in MOVES.items():
        source = ROOT / name
        if source.exists() and not target.exists():
            try:
                source.rename(target)
            except PermissionError:
                sys.exit(f"Windows is using {name}. Close any window or program that has it open, then run again.")
            print(f"moved {name} -> {target.relative_to(ROOT).as_posix()}")
    missing = [n for n, target in MOVES.items() if not target.exists()]
    if missing:
        sys.exit(f"Not found: {', '.join(missing)}")


def rows(name):
    """Data rows of an In-shop annotation file (line 1 = count, line 2 = header)."""
    with open(INSHOP / name, encoding="utf-8") as f:
        next(f), next(f)
        return [line.split() for line in f if line.strip()]


def names(folder, ending):
    """File names in a folder, without the given ending."""
    return {p.name[: -len(ending)] for p in folder.glob("*" + ending)}


def check(partition):
    """Integrity check only: it never looks at which test image matches which."""
    try:
        from PIL import Image
    except ImportError:
        sys.exit("--check needs Pillow:  pip install pillow")

    problems = []

    def same(label, a, b):
        if a != b:
            problems.append(f"{label}: {len(a - b)} only in first, {len(b - a)} only in second, e.g. {sorted(a ^ b)[0]}")

    listed = {r[0] for r in partition}
    on_disk = {p.relative_to(INSHOP).as_posix() for p in (INSHOP / "img").rglob("*.jpg")}
    same("In-shop list vs disk", listed, on_disk)
    same("In-shop list vs boxes", listed, {r[0] for r in rows("list_bbox_inshop.txt")})

    photos = names(CCP / "photos", ".jpg")
    pixel = names(CCP / "annotations" / "pixel-level", ".mat")
    image = names(CCP / "annotations" / "image-level", ".mat")
    same("CCP photos vs annotations", photos, pixel | image)

    people = names(PENN / "PNGImages", ".png")
    same("Penn-Fudan images vs masks", people, names(PENN / "PedMasks", "_mask.png"))
    same("Penn-Fudan images vs annotations", people, names(PENN / "Annotation", ".txt"))

    files = [INSHOP / p for p in sorted(on_disk)]
    files += sorted((CCP / "photos").glob("*.jpg"))
    files += sorted((PENN / "PNGImages").glob("*.png")) + sorted((PENN / "PedMasks").glob("*.png"))
    sizes = Counter()
    for i, path in enumerate(files, 1):
        try:
            with Image.open(path) as im:
                im.load()
                if i <= len(on_disk):
                    sizes[im.size] += 1
        except Exception as error:
            problems.append(f"cannot open {path.relative_to(ROOT).as_posix()}: {error}")
        if i % 5000 == 0:
            print(f"  opened {i}/{len(files)}")

    print(f"In-shop: {len(on_disk)} images, most common sizes {sizes.most_common(3)}")
    print(f"CCP: {len(photos)} photos, {len(pixel)} pixel-level, {len(image)} image-level")
    print(f"Penn-Fudan: {len(people)} images")
    if problems:
        print(f"\n{len(problems)} problems:")
        print("\n".join("  " + p for p in problems[:20]))
        sys.exit(1)
    print("All names match and every image opens.\n")


def pick(items_by_cat, total, rng, minimum):
    """Sample `total` items: a few from every category, the rest at random."""
    chosen, rest = [], []
    for cat in sorted(items_by_cat):
        items = sorted(items_by_cat[cat])
        rng.shuffle(items)
        chosen += items[:minimum]
        rest += items[minimum:]
    rng.shuffle(rest)
    return set(chosen + rest[: max(0, total - len(chosen))])


def category(path):
    """img/WOMEN/Dresses/id_00000002/02_1_front.jpg -> WOMEN/Dresses"""
    return "/".join(path.split("/")[1:3])


def build_subset(partition, n_items, n_val, seed):
    if SUBSET.exists():
        print("data/subset already exists, left as it is. Rename or delete it to build a new one.")
        return

    # Official training rows only. Test items stop here.
    images, cats = defaultdict(list), defaultdict(set)
    for path, item, split in partition:
        if split == "train":
            images[item].append(path)
            cats[item].add(category(path))

    by_cat = defaultdict(set)
    for item, c in cats.items():
        if len(c) == 1:  # skip items filed under two categories: ambiguous label
            by_cat[next(iter(c))].add(item)

    rng = random.Random(seed)
    chosen = pick(by_cat, n_items, rng, minimum=3)

    # A validation item needs at least one query and one gallery image.
    can_validate = {c: {i for i in s & chosen if len(images[i]) >= 2} for c, s in by_cat.items()}
    val = pick(can_validate, n_val, rng, minimum=1)

    split_of = {}
    for item in sorted(chosen):
        paths = sorted(images[item])
        if item in val:
            rng.shuffle(paths)
            half = len(paths) // 2
            split_of.update({p: "val_query" for p in paths[:half]})
            split_of.update({p: "val_gallery" for p in paths[half:]})
        else:
            split_of.update({p: "train" for p in paths})

    absent = [p for p in split_of if not (INSHOP / p).is_file()]
    if absent:
        sys.exit(f"{len(absent)} images are missing, e.g. {absent[0]}. Was img.zip fully extracted?")

    building = SUBSET.with_name("subset_building")
    if building.exists():
        sys.exit("data/subset_building is left over from an interrupted run. Delete it and run again.")
    building.mkdir()

    boxes = {r[0]: r[3:7] for r in rows("list_bbox_inshop.txt")}
    count, items = Counter(), defaultdict(set)
    with open(building / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["path", "split", "item_id", "gender", "category", "x1", "y1", "x2", "y2"])
        for path, split in sorted(split_of.items()):
            item = path.split("/")[3]
            rel = f"{split}/{path[len('img/'):]}"
            (building / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(INSHOP / path, building / rel)
            out.writerow([rel, split, item, *category(path).split("/"), *(int(v) for v in boxes[path])])
            count[split] += 1
            items[split].add(item)
    building.rename(SUBSET)

    print("Subset ready in data/subset (official training items only)")
    for split in ("train", "val_query", "val_gallery"):
        print(f"  {split:12} {len(items[split]):4} items  {count[split]:5} images")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="also test names and open every image")
    ap.add_argument("--items", type=int, default=300, help="training items in the subset, validation included")
    ap.add_argument("--val-items", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    organise()
    partition = rows("list_eval_partition.txt")
    if args.check:
        check(partition)
    build_subset(partition, args.items, args.val_items, args.seed)


if __name__ == "__main__":
    main()
