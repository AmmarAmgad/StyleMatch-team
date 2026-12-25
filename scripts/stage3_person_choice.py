"""Which detected box should find_person return? Compared on the 300 CCP choosing photos.

The detector itself (model, threshold, NMS) is not changed. No CCP test photo is opened.
Each rule gives a region: the chosen box, or the full image if the rule returns None.
Photos with a plain background use the full image under every rule, as in find_region.

Run from the project root:
    python scripts/stage3_person_choice.py
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch import person
from stylematch.ccp import iou_and_dice, load_photo, load_split, load_targets
from stylematch.region import has_plain_background
from stylematch.segment import segment

OUT = ROOT / "outputs" / "stage3"
MIN_HEIGHTS = (0.3, 0.4, 0.5, 0.6, 0.7)
RULES = ["always full image", "most certain", "largest", *(f"largest, height >= {h}" for h in MIN_HEIGHTS)]


def choose(rule, boxes, image_height):
    if rule == "always full image" or not len(boxes):
        return None
    if rule == "most certain":
        return boxes[0]
    minimum = float(rule.split(">= ")[1]) if ">=" in rule else 0
    return person.largest_box(boxes, image_height, minimum)


def score(name):
    photo, truth = load_photo(name), load_targets(name)
    saved = person.load_detector()
    boxes = np.zeros((0, 4))
    if not has_plain_background(photo):
        boxes, _ = person.detect_people(photo, saved["svm"], saved["min_score"], saved["max_iou"])
    rows = []
    for rule in RULES:
        box = choose(rule, boxes, photo.shape[0])
        x1, y1, x2, y2 = (0, 0, photo.shape[1], photo.shape[0]) if box is None else (int(round(v)) for v in box)
        region = np.zeros(photo.shape[:2], bool)
        region[y1:y2, x1:x2] = True
        mask = np.zeros_like(region)
        mask[y1:y2, x1:x2] = segment(photo[y1:y2, x1:x2])[0]
        person_inside = (region & truth["foreground"]).sum() / truth["foreground"].sum()
        rows.append((box is not None, person_inside > 0.7, iou_and_dice(region, truth["foreground"])[0],
                     iou_and_dice(mask, truth["clothing"])[0]))
    return rows


def main():
    names = load_split("choose")
    start = time.time()
    score(names[0])
    print(f"one photo {time.time() - start:.1f} s, {len(names)} photos", flush=True)
    r = np.array(Parallel(n_jobs=8, verbose=1)(delayed(score)(n) for n in names), float)
    print(f"{'rule':24} {'boxes':>6} {'box has >70% of person':>23} {'region IoU':>11} {'clothing IoU':>13}")
    table = []
    for i, rule in enumerate(RULES):
        has_box = r[:, i, 0] == 1
        good = int(r[has_box, i, 1].sum())
        table.append([rule, int(has_box.sum()), good, f"{r[:, i, 2].mean():.4f}", f"{r[:, i, 3].mean():.4f}"])
        print(f"{rule:24} {table[-1][1]:6} {good:23} {table[-1][3]:>11} {table[-1][4]:>13}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "person_choice.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["rule", "boxes", "box_covers_70pct_of_person", "region_iou_foreground", "segmentation_iou_clothing"], *table])


if __name__ == "__main__":
    main()
