"""Report stage 4 on validation, time the search, and save features and index for stage 5.

Every choice was made on the tuning set by stage4_tune.py. Nothing is chosen here.

Run from the project root:
    python scripts/stage4_evaluate.py
"""
import csv
import random
import sys
import time
from functools import partial
from math import comb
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
from stylematch.bovw import InvertedIndex, stack, tf_idf, word_counts
from stylematch.color import histogram_intersection
from stylematch.data import load_full_training, load_metadata
from stylematch.features import sift_features, simple_features
from stylematch.garment_type import BODY_PART, MERGE
from stylematch.search import FEATURES, both_recalls, combine, similarities

print = partial(print, flush=True)
OUT = ROOT / "outputs" / "stage4"
MODEL = ROOT / "models" / "stage4_search.joblib"
STORE = ROOT / "data" / "features"
KS = (1, 5, 10, 20)
CATALOGUE = 12612  # images in the official gallery; here the images are training images
NAMES = {"color": "Colour", "hog": "HOG", "edges": "Edges", "bovw": "SIFT visual words", "combination": "Combination"}


def compute(records, model, pool, keep_sift):
    """All features of a list of records, as one dictionary of matrices."""
    simple = pool(delayed(simple_features)(r) for r in records)
    sift = pool(delayed(sift_features)(r, model["enlarge"]) for r in records)
    color = "color_masked" if model["use_mask"] else "color"
    data = {"records": [{k: r[k] for k in ("path", "item_id", "variant", "gender", "category", "box")} for r in records],
            "color": np.array([s[color] for s in simple]), "hog": np.array([s["hog"] for s in simple]),
            "edges": np.array([s["edges"] for s in simple]),
            "bovw": tf_idf(stack([word_counts(d, model["words"]) for _, d in sift]), model["idf"])}
    if keep_sift:  # stage 5 needs the raw keypoints for the ratio test and RANSAC
        data["keypoints"], data["descriptors"] = [p for p, _ in sift], [d for _, d in sift]
    return data


def random_ranking(queries, gallery, cross):
    """Expected Recall@K of a random order."""
    chances = []
    for q in queries:
        same = [g for g in gallery if g["item_id"] == q["item_id"]]
        own = sum(g["variant"] == q["variant"] for g in same) if cross else 0
        n, correct = len(gallery) - own, len(same) - own
        if correct:
            chances.append([1 - comb(n - correct, k) / comb(n, k) for k in KS])
    return dict(zip(KS, np.mean(chances, axis=0)))


def bar_chart(table):
    """Two panels: the standard metric at K=1 and the cross-variant metric at K=10."""
    order = [*NAMES.values(), "Random ranking"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (metric, k, title) in zip(axes, (("standard", 1, "Standard Recall@1"), ("cross-variant", 10, "Cross-variant Recall@10"))):
        values = [table[name, metric][k] for name in order]
        ax.barh(order, values, height=0.6, color="#2a78d6")
        for y, v in enumerate(values):
            ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=10, color="#333333")
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False)
        ax.grid(axis="x", color="#e5e5e5")
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("Stage 4 on validation (400 unseen training items)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "results_chart.png", dpi=130)
    plt.close(fig)


def speed(model, catalogue, index, val):
    """Time of one search, and of plain SIFT matching on a small sample."""
    records, steps = random.Random(0).sample(load_metadata("val_query"), 30), []
    for r in records:
        t = [time.perf_counter()]
        simple = simple_features(r)
        _, descriptors = sift_features(r, model["enlarge"])
        t.append(time.perf_counter())
        words = tf_idf(word_counts(descriptors, model["words"]), model["idf"])
        t.append(time.perf_counter())
        by_words = index.search(words)
        t.append(time.perf_counter())
        color = simple["color_masked" if model["use_mask"] else "color"]
        parts = {"color": histogram_intersection(color[None], catalogue["color"]), "hog": simple["hog"][None] @ catalogue["hog"].T,
                 "edges": simple["edges"][None] @ catalogue["edges"].T, "bovw": by_words}
        np.argsort(-combine(parts, model["scaling"], model["weights"])[0])
        t.append(time.perf_counter())
        steps.append(np.diff(t) * 1000)
    median = np.median(steps, axis=0)
    lines = [[f"features of the query photo (ms)", f"{median[0]:.1f}"], ["descriptors to visual words (ms)", f"{median[1]:.1f}"],
             [f"visual-word index, {index.photos_of_word.shape[1]} photos (ms)", f"{median[2]:.2f}"],
             ["other similarities, sum and sorting (ms)", f"{median[3]:.1f}"], ["whole search (ms)", f"{np.median(np.sum(steps, axis=1)):.1f}"]]

    matcher, times = cv2.BFMatcher(), []
    sample = [d.astype(np.float32) for d in random.Random(0).sample(val["val_gallery"]["descriptors"], 100) if len(d) >= 2]
    for d in random.Random(1).sample(val["val_query"]["descriptors"], 5):
        start = time.perf_counter()
        for g in sample:
            [m for m, n in matcher.knnMatch(d.astype(np.float32), g, k=2) if m.distance < 0.75 * n.distance]
        times.append((time.perf_counter() - start) * 1000 / len(sample))
    one = float(np.median(times))
    photos = index.photos_of_word.shape[1]
    lines += [["plain SIFT matching, per catalogue photo, measured on 5 x 100 pairs (ms)", f"{one:.2f}"],
              [f"plain SIFT matching, {photos} photos, estimated (s)", f"{one * photos / 1000:.0f}"]]
    print("\nspeed (median of 30 queries)")
    for label, value in lines:
        print(f"  {label:78} {value}")
    with open(OUT / "speed.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["measure", "value"], *lines])


def main():
    start = time.time()
    STORE.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL)
    print(f"enlarge {model['enlarge']}x, {len(model['words'])} words, colour mask {model['use_mask']}, weights {model['weights']}")
    val = {}
    with Parallel(n_jobs=6) as pool:
        for split in ("val_query", "val_gallery"):
            val[split] = compute(load_metadata(split), model, pool, keep_sift=True)
            joblib.dump(val[split], STORE / f"{split}.joblib", compress=1)
            print(f"{split} features saved after {time.time() - start:.0f} s")
        catalogue = compute(random.Random(42).sample(load_full_training(), CATALOGUE), model, pool, keep_sift=False)
        joblib.dump(catalogue, STORE / "speed_catalogue.joblib", compress=1)
        print(f"{CATALOGUE} catalogue photos after {time.time() - start:.0f} s")

    q, g = val["val_query"], val["val_gallery"]
    index = InvertedIndex(g["bovw"])
    joblib.dump(index, STORE / "val_gallery_index.joblib", compress=1)
    parts = similarities(q, g, index)
    systems = {**{NAMES[f]: parts[f] for f in FEATURES}, NAMES["combination"]: combine(parts, model["scaling"], model["weights"])}
    table = {}
    for name in NAMES.values():
        standard, cross, used = both_recalls(systems[name], q["records"], g["records"], KS)
        table[name, "standard"], table[name, "cross-variant"] = standard, cross
    for metric, cross in (("standard", False), ("cross-variant", True)):
        table["Random ranking", metric] = random_ranking(q["records"], g["records"], cross)
    for metric in ("standard", "cross-variant"):
        print(f"\n{metric}, {len(q['records']) if metric == 'standard' else used} validation queries")
        for name in [*NAMES.values(), "Random ranking"]:
            print(f"  {name:18}" + "".join(f"  R@{k} {table[name, metric][k]:.4f}" for k in KS))
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["system", "metric", *(f"recall_{k}" for k in KS)],
                                 *([n, m, *(f"{v[k]:.4f}" for k in KS)] for (n, m), v in table.items())])

    print("\ncombination, cross-variant Recall@10 per body group")
    part = np.array([BODY_PART.get(MERGE.get(r["category"], r["category"]), "suiting") for r in q["records"]])
    rows = []
    for group in ("upper", "lower", "full"):
        i = np.flatnonzero(part == group)
        _, cross, used = both_recalls(systems["Combination"][i], [q["records"][j] for j in i], g["records"], (10,))
        rows.append([group, used, f"{cross[10]:.4f}"])
        print(f"  {group:6} {used:4} queries  {cross[10]:.4f}")
    with open(OUT / "body_groups.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["body_group", "queries", "cross_variant_recall_10"], *rows])

    bar_chart(table)
    speed(model, catalogue, InvertedIndex(catalogue["bovw"]), val)
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
