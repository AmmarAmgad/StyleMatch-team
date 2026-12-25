"""Figures of stage 4: keypoints, visual words, search successes and failures.

Needs the model of stage4_tune.py and the features of stage4_evaluate.py.

Run from the project root:
    python scripts/stage4_figures.py
"""
import random
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage4_evaluate import MODEL, OUT, STORE
from stylematch.bovw import nearest_words
from stylematch.crop import crop_garment
from stylematch.data import load_image, load_metadata, load_vocabulary_data
from stylematch.features import sift_features
from stylematch.search import combine, similarities

# Picked by eye from training photos: two printed, two plain.
GARMENTS = (("printed", "train/MEN/Tees_Tanks/id_00005396/01_1_front.jpg"),
            ("printed", "train/WOMEN/Tees_Tanks/id_00001420/02_1_front.jpg"),
            ("plain", "train/WOMEN/Tees_Tanks/id_00006242/12_1_front.jpg"),
            ("plain", "train/WOMEN/Tees_Tanks/id_00003523/61_1_front.jpg"))


def crop_of(record):
    return crop_garment(load_image(record), record["box"])


def draw_keypoints(enlarge):
    train = {r["path"]: r for r in load_metadata("train")}
    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    for ax, (kind, path) in zip(axes, GARMENTS):
        crop, (points, _) = crop_of(train[path]), sift_features(train[path], enlarge)
        ax.imshow(crop)
        for x, y, size, _ in points:
            ax.add_patch(plt.Circle((x, y), size / 2, fill=False, color="red", linewidth=0.7))
        ax.set_title(f"{kind}: {len(points)} keypoints")
        ax.axis("off")
    fig.suptitle(f"SIFT keypoints on the crop, enlarged {enlarge}x (training photos)")
    fig.tight_layout()
    fig.savefig(OUT / "keypoints.png", dpi=120)
    plt.close(fig)


def patch(record, point):
    """The image area that a SIFT descriptor looks at: about 6 times the keypoint size."""
    crop, (x, y, size, _) = crop_of(record), point
    half = max(3, int(round(3 * size)))
    crop = cv2.copyMakeBorder(crop, half, half, half, half, cv2.BORDER_REPLICATE)
    x, y = int(round(x)), int(round(y))
    return cv2.resize(crop[y:y + 2 * half, x:x + 2 * half], (64, 64), interpolation=cv2.INTER_CUBIC)


def draw_words(model, pool):
    """6 random visual words; for each, the 5 closest patches from 5 different items."""
    rng = random.Random(42)
    records = rng.sample(load_vocabulary_data(), 1500)
    sift = pool(delayed(sift_features)(r, model["enlarge"]) for r in records)
    owner = np.concatenate([np.full(len(d), i) for i, (_, d) in enumerate(sift)])
    points = np.concatenate([p for p, _ in sift])
    descriptors = np.concatenate([d for _, d in sift])
    words = np.concatenate([nearest_words(d, model["words"]) for _, d in sift])
    photos = {w: len(set(owner[words == w])) for w in range(len(model["words"]))}
    chosen = rng.sample([w for w, n in photos.items() if n >= 20], 6)
    fig, axes = plt.subplots(6, 5, figsize=(6.5, 8.2))
    for row, w in zip(axes, chosen):
        members = np.flatnonzero(words == w)
        distance = np.linalg.norm(descriptors[members].astype(np.float32) - model["words"][w], axis=1)
        items, best = set(), []
        for m in members[np.argsort(distance)]:
            if records[owner[m]]["item_id"] not in items:
                items.add(records[owner[m]]["item_id"])
                best.append(m)
        for ax, m in zip(row, best):
            ax.imshow(patch(records[owner[m]], points[m]))
        for ax in row:
            ax.set_xticks([]), ax.set_yticks([])
        row[0].set_ylabel(f"word {w}\nin {photos[w]} of 1500", fontsize=9)
    fig.suptitle("6 random visual words, 5 closest patches each (training photos)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "visual_words.png", dpi=120)
    plt.close(fig)


def cross_variant_order(scores, query, gallery):
    """Gallery order without the query's own variant, and the rank of the first correct photo."""
    same = np.array([g["item_id"] == query["item_id"] for g in gallery])
    own = same & np.array([g["variant"] == query["variant"] for g in gallery])
    correct = same & ~own
    order = np.argsort(-np.where(own, -np.inf, scores), kind="stable")
    return order, correct, int(correct[order].argmax()) + 1 if correct.any() else None


def draw_row(axes, query, order, correct, rank, gallery, name):
    axes[0].imshow(crop_of(query))
    axes[0].set_title(f"QUERY {query['item_id']}\n{name}", fontsize=9)
    for i, ax in enumerate(axes[1:6]):
        g = gallery[order[i]]
        ax.imshow(crop_of(g))
        ax.set_title(f"#{i + 1} {'CORRECT' if correct[order[i]] else 'wrong'}\n{g['item_id']}", fontsize=9,
                     color="green" if correct[order[i]] else "red")
    if len(axes) == 7:
        g = gallery[order[rank - 1]]
        axes[6].imshow(crop_of(g))
        axes[6].set_title(f"first correct: #{rank}\n{g['item_id']}", fontsize=9, color="green")
    for ax in axes:
        ax.axis("off")


def draw_searches(model):
    q, g = joblib.load(STORE / "val_query.joblib"), joblib.load(STORE / "val_gallery.joblib")
    parts = similarities(q, g, joblib.load(STORE / "val_gallery_index.joblib"))
    combined = combine(parts, model["scaling"], model["weights"])
    queries, gallery = q["records"], g["records"]
    found = []
    for i, query in enumerate(queries):
        c, k = cross_variant_order(combined[i], query, gallery), cross_variant_order(parts["color"][i], query, gallery)
        if c[2]:
            found.append((i, c, k))
    good = [f for f in found if f[1][2] <= 5 and f[2][2] > 10]
    bad = [f for f in found if f[1][2] > 10]
    print(f"{len(found)} cross-variant queries: combination in top 5 while colour is not in top 10: {len(good)}; "
          f"combination not in top 10: {len(bad)}", flush=True)

    def pick(group):  # three different items
        by_item = {}
        for f in random.Random(42).sample(group, len(group)):
            by_item.setdefault(queries[f[0]]["item_id"], f)
        return list(by_item.values())[:3]

    fig, axes = plt.subplots(6, 7, figsize=(15, 17))
    for n, (i, c, k) in enumerate(pick(good)):
        draw_row(axes[2 * n], queries[i], *c, gallery, "COMBINATION")
        draw_row(axes[2 * n + 1], queries[i], *k, gallery, "COLOUR ONLY")
    fig.suptitle("Same garment in another colour: found by the combination, missed by colour alone (validation, own variant hidden)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "search_successes.png", dpi=90)
    plt.close(fig)

    fig, axes = plt.subplots(3, 7, figsize=(15, 9))
    for row, (i, c, _) in zip(axes, pick(bad)):
        draw_row(row, queries[i], *c, gallery, "COMBINATION")
    fig.suptitle("Failures: no correct garment in the top 10 (validation, own variant hidden)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "search_failures.png", dpi=90)
    plt.close(fig)


def main():
    model = joblib.load(MODEL)
    draw_keypoints(model["enlarge"])
    with Parallel(n_jobs=6) as pool:
        draw_words(model, pool)
    draw_searches(model)


if __name__ == "__main__":
    main()
