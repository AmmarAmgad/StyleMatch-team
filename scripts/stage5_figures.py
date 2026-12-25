"""Figures of stage 5: match lines before and after RANSAC, and end-to-end examples.

Run from the project root:
    python scripts/stage5_figures.py
"""
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.crop import crop_garment
from stylematch.data import load_image, load_metadata
from stylematch.features import sift_features
from stylematch.matching import match_crops
from stylematch.pipeline import load_model, load_settings, search

OUT = ROOT / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
# Pairs of training photos of one item, picked by eye: one where matching works, two hard ones.
PAIRS = (("printed, works well", "train/WOMEN/Graphic_Tees/id_00001230/01_1_front.jpg", "full"),
         ("printed, hard", "train/WOMEN/Tees_Tanks/id_00001420/02_1_front.jpg", "additional"),
         ("plain, hard", "train/WOMEN/Tees_Tanks/id_00006242/12_1_front.jpg", "additional"))


def crop_of(record):
    return crop_garment(load_image(record), record["box"])


def draw_pair(ax, a, b, pa, pb, agree, title):
    """Two crops side by side with a line for every match."""
    height = max(a.shape[0], b.shape[0])
    canvas = np.full((height, a.shape[1] + 20 + b.shape[1], 3), 255, np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1] + 20:] = b
    ax.imshow(canvas)
    for (x1, y1), (x2, y2), ok in zip(pa, pb, agree):
        ax.plot([x1, x2 + a.shape[1] + 20], [y1, y2], color="lime" if ok else "red", linewidth=0.9)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def draw_matches():
    settings, enlarge = load_settings(), load_model()["enlarge"]
    train = load_metadata("train")
    fig, axes = plt.subplots(2, len(PAIRS), figsize=(5 * len(PAIRS), 9))
    for column, (kind, path, other) in zip(axes.T, PAIRS):
        first = next(r for r in train if r["path"] == path)
        same = [r for r in train if r["item_id"] == first["item_id"] and r["variant"] == first["variant"] and r["path"] != path]
        second = next((r for r in same if other in r["path"]), same[0])
        (pa, da), (pb, db) = sift_features(first, enlarge), sift_features(second, enlarge)
        m = match_crops(pa, da, pb, db, settings["ratio"], settings["threshold"])
        i, j = m["matches"].T
        name = f"{kind}, {first['item_id']}: {Path(path).stem} / {Path(second['path']).stem}"
        draw_pair(column[0], crop_of(first), crop_of(second), pa[i, :2], pb[j, :2], m["agree"], f"{name}\nafter the ratio test: {len(i)} matches")
        keep = m["agree"]
        draw_pair(column[1], crop_of(first), crop_of(second), pa[i[keep], :2], pb[j[keep], :2], keep[keep], f"after RANSAC: {m['inliers']} inliers")
        print(name, len(i), "matches,", m["inliers"], "inliers")
    fig.suptitle("SIFT matches (training photos): green = agrees with the transformation, red = rejected by RANSAC")
    fig.tight_layout()
    fig.savefig(OUT / "matches.png", dpi=110)
    plt.close(fig)


def draw_end_to_end():
    """4 random validation photos through search(), without an annotated box."""
    records = random.Random(42).sample(load_metadata("val_query"), 4)
    gallery = {r["path"]: r for r in load_metadata("val_gallery")}
    fig, axes = plt.subplots(4, 6, figsize=(15, 14))
    for row, r in zip(axes, records):
        image = load_image(r)
        found = search(image, k=5)
        x1, y1, x2, y2 = found["box"]
        row[0].imshow(image)
        row[0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=2))
        row[0].set_title(f"QUERY {r['item_id']}\n{r['category']}\nroute: {found['route']}, type: {found['garment_type']}", fontsize=9)
        for ax, result in zip(row[1:], found["results"]):
            ok = result["item_id"] == r["item_id"]
            ax.imshow(crop_of(gallery[result["photo"]]))
            inliers = "not verified" if result["inliers"] is None else f"{result['inliers']} inliers"
            ax.set_title(f"{'CORRECT' if ok else 'wrong'} {result['item_id']}\n{result['category']}\nscore {result['score']:.2f}, {inliers}",
                         fontsize=9, color="green" if ok else "red")
        for ax in row:
            ax.axis("off")
    fig.suptitle("End to end: full validation photo in, automatic crop (red box), 5 best items")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "end_to_end.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    draw_matches()
    draw_end_to_end()
