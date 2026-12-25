"""Rotation and resize test: only the query changes. 200 random validation queries.

Run from the project root (after stage5_tune.py):
    python -u scripts/stage5_robustness.py
"""
import csv
import sys
import time
from functools import partial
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
from stylematch.bovw import InvertedIndex
from stylematch.crop import crop_garment
from stylematch.data import INSHOP, load_image, load_metadata
from stylematch.pipeline import STORE, count_inliers_many, describe, gather, load_model, load_settings
from stylematch.retrieval import rank_gallery, recall_at_k
from stylematch.search import combine, make_shortlist, rerank, similarities

print = partial(print, flush=True)
OUT = ROOT / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
BACKGROUND = (240, 240, 240)  # neutral light grey for the new corners
CHANGES = [("original", 0, 1), ("15 deg", 15, 1), ("45 deg", 45, 1), ("90 deg", 90, 1), ("180 deg", 180, 1),
           ("0.5x", 0, 0.5), ("1.5x", 0, 1.5)]


def change(crop, angle, scale):
    """Rotate and resize a crop. The canvas grows so that nothing is cut off."""
    height, width = crop.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = round(width * cos + height * sin), round(width * sin + height * cos)
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    method = cv2.INTER_AREA if scale < 1 and angle == 0 else cv2.INTER_LINEAR
    if angle == 0:
        return cv2.resize(crop, (new_width, new_height), interpolation=method)
    return cv2.warpAffine(crop, matrix, (new_width, new_height), flags=method, borderValue=BACKGROUND)


def describe_changed(record, angle, scale):
    if "folder" not in record and (INSHOP / record["path"]).exists():
        record = {**record, "folder": INSHOP}  # tuning photos are stored under data/raw/inshop
    return describe(change(crop_garment(load_image(record), record["box"]), angle, scale))


def rank_changed(pool, records, gallery_name, gallery, index, angle, scale, settings, joins=(False,)):
    """Scores of every system for changed queries. One RANSAC system per shortlist type in `joins`."""
    model = load_model()
    q = gather(pool(delayed(describe_changed)(r, angle, scale) for r in records))
    parts = similarities(q, gallery, index)
    combined = combine(parts, model["scaling"], model["weights"])
    systems = {"Colour": parts["color"], "HOG": parts["hog"], "SIFT words": parts["bovw"], "Combination": combined}
    for join in joins:
        shortlists = [make_shortlist(c, w, settings["shortlist"], join) for c, w in zip(combined, parts["bovw"])]
        inliers = count_inliers_many(pool, q, gallery_name, shortlists, settings)
        systems["Combination + RANSAC" + (" (joined shortlist)" if join else "")] = np.array(
            [rerank(c, s, n, settings["weight"]) for c, s, n in zip(combined, shortlists, inliers)])
    return systems


def recalls(similarity, records, gallery, ks=(1, 10)):
    return recall_at_k(rank_gallery(similarity), [r["item_id"] for r in records], [r["item_id"] for r in gallery["records"]], ks)


def chart(table, names):
    """One line per system; two panels, Recall@1 and Recall@10."""
    colors = dict(zip(names, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    x = np.arange(len(CHANGES))
    for ax, k in zip(axes, (1, 10)):
        for name, marker in zip(names, "osD^vP"):
            y = [table[label, name][k] for label, _, _ in CHANGES]
            for part in (x[:5], x[5:]):  # rotations and sizes are separate scales: do not join them
                ax.plot(part, [y[i] for i in part], color=colors[name], marker=marker, markersize=7, linewidth=2,
                        label=name if part[0] == 0 else None)
        ax.set_xticks(x, [label for label, _, _ in CHANGES])
        ax.set_title(f"Standard Recall@{k}", loc="left")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e5e5e5")
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle("Rotated or resized queries, 200 validation photos", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "robustness.png", dpi=120)
    plt.close(fig)


def main():
    start = time.time()
    settings = load_settings()
    print(settings)
    gallery = joblib.load(STORE / "val_gallery.joblib")
    index = InvertedIndex(gallery["bovw"])
    queries = load_metadata("val_query")
    chosen = np.random.default_rng(42).choice(len(queries), 200, replace=False)
    records = [queries[i] for i in chosen]
    joins = (settings["join"],)  # the shortlist kept by stage5_tune.py
    table = {}
    with Parallel(n_jobs=6) as pool:
        for label, angle, scale in CHANGES:
            systems = rank_changed(pool, records, "val_gallery", gallery, index, angle, scale, settings, joins)
            for name, similarity in systems.items():
                table[label, name] = recalls(similarity, records, gallery)
            print(f"{label:9}" + "".join(f"  {n} {table[label, n][1]:.3f}/{table[label, n][10]:.3f}" for n in systems) + f"   {time.time() - start:.0f} s")
    with open(OUT / "robustness.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["query", "system", "recall_1", "recall_10"],
                                 *([c, n, f"{v[1]:.4f}", f"{v[10]:.4f}"] for (c, n), v in table.items())])
    chart(table, list(systems))


if __name__ == "__main__":
    main()
