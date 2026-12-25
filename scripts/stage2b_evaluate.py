"""Final test of the person detector on the 50 Penn-Fudan test images, and a sanity check.

Every setting was fixed on the validation images by stage2b_train.py.

Run from the project root:
    python scripts/stage2b_evaluate.py
"""
import csv
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch import person
from stylematch.data import load_image, load_metadata

OUT = ROOT / "outputs" / "stage2b"


def add_box(ax, box, color, style="-"):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linestyle=style, linewidth=2))


def draw_images(results, filename, title):
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.6))
    for ax, r in zip(axes, results):
        ax.imshow(person.load_photo(r["name"]))
        for box, m in zip(r["boxes"], r["matched"]):
            add_box(ax, box, "lime" if m >= 0 else "red")
        for i, box in enumerate(r["truth"]):
            if i not in r["matched"]:
                add_box(ax, box, "orange", "--")
        ax.set_title(f"{r['name']}\n{r['tp']} correct, {r['fp']} false, {r['missed']} missed", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{title}\ngreen = correct, red = false detection, orange dashed = missed person")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / filename, dpi=110)
    plt.close(fig)


def test_set():
    saved = person.load_detector()
    print(f"settings from validation: C {saved['C']}, threshold {saved['min_score']:.1f}, NMS {saved['max_iou']}")
    results, seconds, top_correct = [], [], 0
    for name in person.load_split("test"):
        image, truth = person.load_photo(name), person.load_boxes(name)
        start = time.perf_counter()
        boxes, scores = person.detect_people(image, saved["svm"], saved["min_score"], saved["max_iou"])
        seconds.append(time.perf_counter() - start)
        matched = person.match(boxes, scores, truth)
        tp = int((matched >= 0).sum())
        results.append({"name": name, "boxes": boxes, "matched": matched, "truth": truth, "added": person.load_added(name),
                        "tp": tp, "fp": len(boxes) - tp, "missed": len(truth) - tp})
        top_correct += len(boxes) > 0 and matched[0] >= 0  # the most certain box

    tp, fp, missed = (sum(r[k] for r in results) for k in ("tp", "fp", "missed"))
    lines = [["images", len(results)], ["annotated people", tp + missed], ["true positives", tp],
             ["false positives", fp], ["missed people", missed],
             ["precision", f"{tp / (tp + fp):.4f}"], ["recall", f"{tp / (tp + missed):.4f}"]]
    for label, flag in (("clearly visible people", False), ("small or occluded people (added list)", True)):
        total = sum(int((r["added"] == flag).sum()) for r in results)
        found = sum(int((r["added"][r["matched"][r["matched"] >= 0]] == flag).sum()) for r in results)
        lines.append([f"recall, {label}", f"{found / total:.4f} ({found}/{total})"])
    lines += [["images with at least one detection", sum(len(r["boxes"]) > 0 for r in results)],
              ["images where the best box is a person (IoU >= 0.5)", int(top_correct)],
              ["seconds per image, mean", f"{np.mean(seconds):.2f}"]]
    print("\nPenn-Fudan test set, IoU >= 0.5")
    for label, value in lines:
        print(f"  {label:52} {value}")
    with open(OUT / "test_results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["measure", "value"], *lines])

    rng = random.Random(42)
    good = [r for r in results if r["tp"] and not r["fp"] and not r["missed"]]
    bad = [r for r in results if r["fp"] or r["missed"]]
    print(f"  {'images with no error at all':52} {len(good)}")
    draw_images(rng.sample(good, 4), "good_detections.png", "4 random test images without errors")
    draw_images(rng.sample(bad, 4), "failures.png", "4 random test images with errors")


def inshop_check():
    """Not a metric: how often does find_person return a box on shop photos (TRAIN split)?"""
    rng = random.Random(42)
    fig, axes = plt.subplots(4, 10, figsize=(17, 8))
    print("\nIn-shop sanity check (train split, not a metric)")
    for block, view in ((axes[:2], "flat"), (axes[2:], "front")):
        records = rng.sample([r for r in load_metadata("train") if r["path"].endswith(f"_{view}.jpg")], 20)
        count = 0
        for ax, r in zip(block.flat, records):
            image = load_image(r)
            box = person.find_person(image)
            ax.imshow(image)
            ax.set_title(f"{view}: {'box' if box else 'None'}", fontsize=9)
            ax.axis("off")
            if box:
                count += 1
                add_box(ax, box, "red")
        print(f"  {view:6} a box in {count}/20 images")
    fig.tight_layout()
    fig.savefig(OUT / "inshop_sanity_check.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    test_set()
    inshop_check()
