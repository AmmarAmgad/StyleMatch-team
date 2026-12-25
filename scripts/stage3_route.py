"""Choose the limit of has_plain_background on training images, then check it on others.

Choosing: In-shop TRAIN (flat-lay and worn) and Penn-Fudan TRAIN.
Checking: In-shop validation, Penn-Fudan validation and 100 CCP photos without pixel labels
(so the CCP images of the segmentation test are not used here).

Run from the project root:
    python scripts/stage3_route.py
"""
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch import person
from stylematch.data import load_image, load_metadata
from stylematch.region import PLAIN_LIMIT, border_busyness, find_region

OUT = ROOT / "outputs" / "stage3"
CCP = ROOT / "data" / "raw" / "ccp"


def load(source, name):
    if source == "inshop":
        return load_image(name)
    if source == "penn":
        return person.load_photo(name)
    return cv2.cvtColor(cv2.imread(str(CCP / "photos" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)


def busyness(source, name):
    return border_busyness(load(source, name))


def route(source, name):
    return find_region(load(source, name))[1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    def is_flat(r):
        return r["path"].endswith("_flat.jpg")

    train = load_metadata("train")
    val = load_metadata("val_query") + load_metadata("val_gallery")
    labelled = {p.stem for p in (CCP / "annotations" / "pixel-level").glob("*.mat")}
    unlabelled = sorted(p.stem for p in (CCP / "photos").glob("*.jpg") if p.stem not in labelled)
    choose = {
        "In-shop train, flat-lay": ("inshop", [r for r in train if is_flat(r)]),
        "In-shop train, worn": ("inshop", rng.sample([r for r in train if not is_flat(r)], 400)),
        "Penn-Fudan train": ("penn", person.load_split("train")),
    }
    check = {
        "In-shop validation, flat-lay": ("inshop", [r for r in val if is_flat(r)]),
        "In-shop validation, worn": ("inshop", [r for r in val if not is_flat(r)]),
        "Penn-Fudan validation": ("penn", person.load_split("val")),
        "CCP, 100 photos": ("ccp", rng.sample(unlabelled, 100)),
    }

    with Parallel(n_jobs=6) as pool:
        values = {g: np.array(pool(delayed(busyness)(s, n) for n in names)) for g, (s, names) in {**choose, **check}.items()}

        # The three groups count equally. Take the middle of the limits with the best score.
        flat, worn, street = (values[g] for g in choose)
        limits = np.arange(0.01, 0.60, 0.01)
        score = np.array([((flat <= t).mean() + (worn <= t).mean() + (street > t).mean()) / 3 for t in limits])
        best = limits[np.isclose(score, score.max())]
        print(f"best limits {best.min():.2f} to {best.max():.2f}, score {score.max():.4f}; "
              f"middle {np.median(best):.2f}, value in region.py {PLAIN_LIMIT}")

        rows = []
        for groups, use in ((choose, "choosing"), (check, "check")):
            for g, (source, names) in groups.items():
                plain = int((values[g] <= PLAIN_LIMIT).sum())
                rows.append([use, g, len(names), plain, f"{plain / len(names):.4f}"])
                print(f"  {use:9} {g:30} plain {plain:4}/{len(names):4} = {plain / len(names):.3f}", flush=True)

        print("routes taken by find_region:")
        for g, (source, names) in check.items():
            routes = Counter(pool(delayed(route)(source, n) for n in names))
            rows += [["route", f"{g}: {r}", len(names), n, f"{n / len(names):.4f}"] for r, n in routes.items()]
            print(f"  {g:30} {dict(routes)}", flush=True)

    with open(OUT / "route_check.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["use", "group", "images", "count", "share"], *rows])

    # The errors on the images used for checking: what do they look like?
    fig, axes = plt.subplots(2, 8, figsize=(16, 5.4))
    wrong = [("inshop", n) for g in list(check)[:2] for n, v in zip(check[g][1], values[g]) if v > PLAIN_LIMIT]
    plain_ccp = [("ccp", n) for n, v in zip(check["CCP, 100 photos"][1], values["CCP, 100 photos"]) if v <= PLAIN_LIMIT]
    for axes_row, group, title in ((axes[0], wrong, "In-shop, not plain"), (axes[1], plain_ccp, "CCP, plain")):
        for ax in axes_row:
            ax.axis("off")
        for ax, (source, name) in zip(axes_row, rng.sample(group, min(8, len(group)))):
            image = load(source, name)
            ax.imshow(image)
            ax.set_title(f"{title} ({border_busyness(image):.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "route_examples.png", dpi=90)


if __name__ == "__main__":
    main()
