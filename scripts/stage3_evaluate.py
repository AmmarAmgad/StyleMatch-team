"""Test the segmentation once: masks on 704 CCP photos, boxes on In-shop validation.

All settings were fixed on the 300 choosing photos by stage3_tune.py.

Run from the project root:
    python scripts/stage3_evaluate.py
"""
import csv
import random
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage3_tune import centred_rectangle
from stylematch.ccp import iou_and_dice, load_photo, load_split, load_targets
from stylematch.crop import widen_box
from stylematch.data import load_image, load_metadata
from stylematch.garment_type import BODY_PART, load_labelled
from stylematch.person import iou
from stylematch.region import find_region
from stylematch.segment import SETTINGS, segment, segmentation_steps

OUT = ROOT / "outputs" / "stage3"
TARGETS = ("clothing", "foreground")
RECTANGLE = {"clothing": (0.3, 0.6), "foreground": (0.3, 0.9)}  # best on the choosing photos
SYSTEMS = ("whole image", "centred rectangle", "region box from find_region",
           "segmentation, full photo", "segmentation, find_region")


def segment_region(image):
    """find_region, then segment inside it. Mask and box in full-image coordinates."""
    (x1, y1, x2, y2), route = find_region(image)
    part, box, worked = segment(image[y1:y2, x1:x2])
    mask = np.zeros(image.shape[:2], bool)
    mask[y1:y2, x1:x2] = part
    region = np.zeros_like(mask)
    region[y1:y2, x1:x2] = True
    return mask, (box[0] + x1, box[1] + y1, box[2] + x1, box[3] + y1), worked, route, region


def score_ccp(name):
    photo, truth = load_photo(name), load_targets(name)
    full_mask, _, full_worked = segment(photo)
    region_mask, _, region_worked, route, region = segment_region(photo)
    scores = []
    for t in TARGETS:
        masks = (np.ones_like(full_mask), centred_rectangle(full_mask.shape, RECTANGLE[t]), region, full_mask, region_mask)
        scores.append([iou_and_dice(m, truth[t]) for m in masks])
    return scores, full_worked, region_worked, route


def score_inshop(record):
    image = load_image(record)
    truth = [widen_box(record["box"], image.shape[1])]
    _, box, worked, route, _ = segment_region(image)
    return iou(box, truth)[0], iou((0, 0, image.shape[1], image.shape[0]), truth)[0], worked, route


def outline(ax, mask, color):
    ax.contour(mask, levels=[0.5], colors=color, linewidths=1.8)


def draw_ccp(names, scores, filename, title):
    fig, axes = plt.subplots(1, 6, figsize=(16, 5))
    for ax, name in zip(axes, names):
        photo = load_photo(name)
        mask, _, worked = segment(photo)
        ax.imshow(photo)
        outline(ax, np.pad(load_targets(name)["clothing"], 1)[1:-1, 1:-1], "lime")
        if worked:
            outline(ax, mask, "red")
        ax.set_title(f"{name}  IoU {scores[name]:.2f}" + ("" if worked else "\n(failed: whole image)"), fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{title}\ngreen = labelled clothing, red = our mask")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=110)
    plt.close(fig)


def draw_steps():
    """Every step on one plain and one street image; neither is a test image."""
    rng = random.Random(3)
    plain = rng.choice([r for r in load_metadata("train") if r["path"].endswith("_1_front.jpg")])
    street = rng.choice(load_split("choose"))
    fig, axes = plt.subplots(2, 8, figsize=(20, 7))
    for row, image, name in ((axes[0], load_image(plain), f"In-shop train\n{plain['item_id']}"),
                             (axes[1], load_photo(street), f"CCP choosing\n{street}")):
        row[0].imshow(image)
        row[0].set_title(name)
        for ax, (step, picture) in zip(row[1:], segmentation_steps(image).items()):
            ax.imshow(picture, cmap="gray", vmin=0, vmax=255)
            ax.set_title(step)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "steps.png", dpi=100)
    plt.close(fig)


def draw_inshop(records):
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.4))
    for ax, r in zip(axes, records):
        image = load_image(r)
        mask, box, worked, route, _ = segment_region(image)
        truth = widen_box(r["box"], image.shape[1])
        ax.imshow(image)
        if worked:
            outline(ax, mask, "red")
        for (x1, y1, x2, y2), color in ((truth, "lime"), (box, "red")):
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.8, linestyle="--"))
        ax.set_title(f"{r['label']}  box IoU {iou(box, [truth])[0]:.2f}\n{route}{'' if worked else ', failed: whole region'}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Random In-shop validation photos: green dashed = annotated box, red = our mask and box")
    fig.tight_layout()
    fig.savefig(OUT / "inshop_random.png", dpi=110)
    plt.close(fig)


def main():
    print(f"settings {SETTINGS}")
    start = time.time()
    score_ccp(load_split("choose")[0])
    test = load_split("test")
    print(f"one CCP photo takes {time.time() - start:.1f} s, {len(test)} to do in 8 processes", flush=True)
    rows = []

    with Parallel(n_jobs=8, verbose=1) as pool:
        results = pool(delayed(score_ccp)(n) for n in test)
        scores = np.array([r[0] for r in results])  # photo, target, system, (IoU, Dice)
        print(f"\nCCP test, {len(test)} photos (mean per photo)")
        for t, target in enumerate(TARGETS):
            print(f"  target: {target}")
            for s, system in enumerate(SYSTEMS):
                (i, d), median = scores[:, t, s].mean(axis=0), np.median(scores[:, t, s, 0])
                rows.append(["CCP", target, system, len(test), f"{i:.4f}", f"{d:.4f}", f"{median:.4f}"])
                print(f"    {system:28} IoU {i:.4f}  Dice {d:.4f}  median IoU {median:.4f}")
        failed_full, failed_region = (sum(not r[k] for r in results) for k in (1, 2))
        print(f"  no usable mask: full photo {failed_full}, find_region {failed_region}; routes {dict(Counter(r[3] for r in results))}")

        records = load_labelled(["val_query", "val_gallery"])
        found = pool(delayed(score_inshop)(r) for r in records)
    part = np.array([BODY_PART[r["label"]] for r in records])
    values = np.array([f[:3] for f in found], float)
    print("\nIn-shop validation, box IoU with the widened annotated box")
    for name in ("upper", "lower", "full", "all"):
        v = values[part == name] if name != "all" else values
        rows.append(["In-shop", name, "automatic box", len(v), f"{v[:, 0].mean():.4f}", "", f"{np.median(v[:, 0]):.4f}"])
        rows.append(["In-shop", name, "whole image", len(v), f"{v[:, 1].mean():.4f}", "", f"{np.median(v[:, 1]):.4f}"])
        print(f"  {name:6} {len(v):5} photos  automatic {v[:, 0].mean():.4f} (>= 0.5 in {(v[:, 0] >= 0.5).mean():.1%})"
              f"  whole image {v[:, 1].mean():.4f}  mask usable {v[:, 2].mean():.1%}")

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["dataset", "target", "system", "photos", "mean_iou", "mean_dice", "median_iou"], *rows])
    clothing = {n: s for n, s in zip(test, scores[:, 0, 3, 0])}
    with open(OUT / "ccp_test_per_photo.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", "clothing_iou_full_photo"], *((n, f"{v:.4f}") for n, v in clothing.items())])

    # Good and bad: random photos from the best and the worst quarter by clothing IoU.
    rng, ranked = random.Random(42), sorted(test, key=clothing.get)
    draw_ccp(rng.sample(ranked[-176:], 6), clothing, "ccp_good.png", "6 random CCP test photos from the best quarter")
    draw_ccp(rng.sample(ranked[:176], 6), clothing, "ccp_bad.png", "6 random CCP test photos from the worst quarter")
    draw_inshop(rng.sample(records, 6))
    draw_steps()
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
