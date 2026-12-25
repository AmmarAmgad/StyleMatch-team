"""Evaluate the round-2 garment-type classifier on the validation items, next to round 1.

Needs models/garment_type_hog_svm.joblib from stage2a_train.py and the round-1
predictions in outputs/stage2a/round1/, which are not in the repository (one line per
dataset photo). Nothing is tuned here.

Run from the project root:
    python scripts/stage2a_evaluate.py
"""
import csv
import random
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.crop import crop_garment
from stylematch.data import load_image
from stylematch.garment_type import BODY_PART, MERGE, hog_features, hog_vector, load_labelled, prepare

OUT = ROOT / "outputs" / "stage2a"
ROUND_1 = OUT / "round1" / "predictions.csv"
MODEL = ROOT / "models" / "garment_type_hog_svm.joblib"


def draw_confusion(true, predicted, classes):
    """Rows are true classes. Colour = share of the row, number = images."""
    counts = confusion_matrix(true, predicted, labels=classes)
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    shown = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if counts[i, j]:
                ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), [f"{c} ({n})" for c, n in zip(classes, counts.sum(axis=1))])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class (validation images)")
    ax.set_title("Garment type, HOG + linear SVM, round 2 (validation)")
    ax.spines[:].set_visible(False)
    fig.colorbar(shown, label="Share of the true class", shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=130)
    plt.close(fig)


def draw_hog(cell, pad):
    """One random training image: crop, resized grey image, edge directions."""
    record = random.Random(0).choice(load_labelled(["train"]))
    grey = prepare(record, pad)
    _, picture = hog_vector(grey, cell, visualize=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    axes[0].imshow(crop_garment(load_image(record), record["box"]))
    axes[0].set_title(f"1. Garment crop ({record['label']}, train)")
    axes[1].imshow(grey, cmap="gray")
    axes[1].set_title(f"2. Grey, {'padded, ' if pad else ''}resized to 128x128")
    axes[2].imshow(picture, cmap="gray", vmax=np.percentile(picture, 99.5))
    axes[2].set_title(f"3. HOG: edge directions per {cell}x{cell} px cell")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "hog_example.png", dpi=130)
    plt.close(fig)


def draw_predictions(records, predicted, chosen, filename, title):
    fig, axes = plt.subplots(1, len(chosen), figsize=(2.6 * len(chosen), 4))
    for ax, i in zip(axes, chosen):
        ax.imshow(crop_garment(load_image(records[i]), records[i]["box"]))
        ax.set_title(f"true: {records[i]['label']}\npredicted: {predicted[i]}\n{records[i]['item_id']}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    saved = joblib.load(MODEL)
    records = load_labelled(["val_query", "val_gallery"])
    true = np.array([r["label"] for r in records])
    predicted = saved["model"].predict(hog_features(records, saved["cell"], saved["pad"]))
    with open(ROUND_1, newline="", encoding="utf-8") as f:
        old = {row["path"]: MERGE.get(row["predicted"], row["predicted"]) for row in csv.DictReader(f)}
    old = np.array([old[r["path"]] for r in records])  # Denim counted as Pants, for a fair comparison
    majority = np.full(len(true), saved["majority_class"])
    classes = sorted(set(true))

    print(f"validation: {len({r['item_id'] for r in records})} items, {len(records)} images, {len(classes)} classes")
    summary = []
    for name, p in (("round 1, Denim = Pants", old), ("round 2", predicted), (f"always {majority[0]}", majority)):
        accuracy, macro = accuracy_score(true, p), f1_score(true, p, average="macro", zero_division=0)
        summary.append([name, f"{accuracy:.4f}", f"{macro:.4f}"])
        print(f"  {name:23} accuracy {accuracy:.4f}  macro F1 {macro:.4f}")

    table = []
    print(f"\n{'class':20} {'items':>5} {'images':>6} {'precision':>9} {'recall':>7} {'F1':>7} {'old F1':>7}")
    old_f1 = f1_score(true, old, labels=classes, average=None, zero_division=0)
    scores = precision_recall_fscore_support(true, predicted, labels=classes, zero_division=0)
    for c, p, r, f, n, o in zip(classes, *scores, old_f1):
        items = len({x["item_id"] for x in records if x["label"] == c})
        table.append([c, items, n, f"{p:.4f}", f"{r:.4f}", f"{f:.4f}", f"{o:.4f}"])
        print(f"{c:20} {items:5} {n:6} {p:9.4f} {r:7.4f} {f:7.4f} {o:7.4f}")

    # Body parts: is the exact class right, and is at least the body part right?
    part = np.array([BODY_PART[t] for t in true])
    parts = []
    print(f"\n{'body part':10} {'images':>6}   exact class old -> new   body part old -> new")
    for name in ("upper", "lower", "full", "all"):
        rows = part == name if name != "all" else np.ones(len(part), bool)
        values = []
        for p in (old, predicted):
            exact = (p == true)[rows].mean()
            right_part = (np.array([BODY_PART[x] for x in p]) == part)[rows].mean()
            values += [exact, right_part]
        parts.append([name, rows.sum(), *(f"{v:.4f}" for v in values)])
        print(f"{name:10} {rows.sum():6}   {values[0]:.4f} -> {values[2]:.4f}         {values[1]:.4f} -> {values[3]:.4f}")

    for filename, header, rows in (
        ("body_parts.csv", ["body_part", "images", "exact_round1", "part_round1", "exact_round2", "part_round2"], parts),
        ("summary.csv", ["system", "accuracy", "macro_f1"], summary),
        ("per_class.csv", ["class", "items", "images", "precision", "recall", "f1", "f1_round1"], table),
        ("predictions.csv", ["path", "true", "predicted"],
         [[r["path"], t, p] for r, t, p in zip(records, true, predicted)]),
    ):
        with open(OUT / filename, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header, *rows])

    draw_confusion(true, predicted, classes)
    draw_hog(saved["cell"], saved["pad"])
    rng = random.Random(42)
    right, wrong = np.flatnonzero(true == predicted).tolist(), np.flatnonzero(true != predicted).tolist()
    draw_predictions(records, predicted, rng.sample(right, 6), "correct_predictions.png", "6 random correct predictions (validation)")
    draw_predictions(records, predicted, rng.sample(wrong, 6), "wrong_predictions.png", "6 random wrong predictions (validation)")
    print("\nsaved tables and figures in outputs/stage2a/")


if __name__ == "__main__":
    main()
