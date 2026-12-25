"""Choose the segmentation settings and the centred rectangle on the 300 choosing photos.

The target for the choice is the mean IoU with the clothing mask, full photo as input.
The 704 test photos are not opened here.

Run from the project root:
    python scripts/stage3_tune.py
"""
import csv
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.ccp import iou_and_dice, load_photo, load_split, load_targets
from stylematch.segment import SETTINGS, segment

OUT = ROOT / "outputs" / "stage3"
# A first, wider search (tuning_first_search.csv) had its best closing and opening at the edge
# of the range, so this second search is centred on them.
BLUR = (5, 9)
CANNY = ((30, 90), (50, 150), (80, 200))
CLOSING = (3, 5, 7, 9)
OPENING = (13, 17, 25, 33)
RECTANGLES = [(w, h) for w in (0.2, 0.3, 0.4, 0.5) for h in (0.5, 0.6, 0.7, 0.8, 0.9)]  # shares of width, height


def centred_rectangle(shape, share):
    height, width = shape
    h, w = share[1] * height / 2, share[0] * width / 2
    mask = np.zeros(shape, bool)
    mask[int(height / 2 - h):int(height / 2 + h), int(width / 2 - w):int(width / 2 + w)] = True
    return mask


def score_image(name, options):
    """IoU for both targets, for every setting and every rectangle."""
    photo, targets = load_photo(name), load_targets(name)
    masks = [segment(photo, s)[0] for s in options]
    masks += [centred_rectangle(photo.shape[:2], r) for r in RECTANGLES]
    return [[iou_and_dice(m, targets[t])[0] for t in ("clothing", "foreground")] for m in masks]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    options = [dict(zip(("blur", "canny", "closing", "opening"), v)) for v in product(BLUR, CANNY, CLOSING, OPENING)]
    names = load_split("choose")
    start = time.time()
    score_image(names[0], options)
    print(f"{len(options)} settings, {len(names)} photos; one photo takes {time.time() - start:.1f} s", flush=True)
    scores = np.array(Parallel(n_jobs=8, verbose=1)(delayed(score_image)(n, options) for n in names)).mean(axis=0)

    order = sorted(range(len(options)), key=lambda i: -scores[i, 0])
    print("best settings by clothing IoU (then foreground IoU):")
    for i in order[:6]:
        print(f"  {scores[i, 0]:.4f}  {scores[i, 1]:.4f}  {options[i]}")
    print(f"settings in segment.py: {SETTINGS}{'' if SETTINGS == options[order[0]] else '  <- UPDATE'}")
    rectangles = scores[len(options):]
    for t, target in enumerate(("clothing", "foreground")):
        i = rectangles[:, t].argmax()
        print(f"best centred rectangle for {target}: {RECTANGLES[i]}  IoU {rectangles[i, t]:.4f}")

    with open(OUT / "tuning.csv", "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["option", "clothing_iou", "foreground_iou"])
        for name, row in zip([*map(str, options), *(f"rectangle {r}" for r in RECTANGLES)], scores):
            out.writerow([name, *(f"{v:.4f}" for v in row)])
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
