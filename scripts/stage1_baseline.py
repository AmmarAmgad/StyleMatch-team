"""Preliminary colour-histogram baseline (validation).

Searches val_query against val_gallery. It never touches the official test images.

Run from the project root:
    python scripts/stage1_baseline.py
"""
import csv
import random
import sys
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.color import color_histogram, histogram_intersection
from stylematch.crop import crop_garment
from stylematch.data import load_image, load_metadata
from stylematch.retrieval import cross_variant_recall_at_k, rank_gallery, recall_at_k

OUT = ROOT / "outputs" / "stage1"
LABEL = "preliminary colour-histogram baseline (validation)"
KS = (1, 5, 10, 20)


def features(records):
    return np.array([color_histogram(crop_garment(load_image(r), r["box"])) for r in records])


def random_recall(queries, gallery, k, cross_variant):
    """Expected Recall@K if the gallery were ranked at random, for context."""
    chances = []
    for q in queries:
        same_item = [g for g in gallery if g["item_id"] == q["item_id"]]
        n, correct = len(gallery), len(same_item)
        if cross_variant:
            own_variant = sum(g["variant"] == q["variant"] for g in same_item)
            n, correct = n - own_variant, correct - own_variant
            if correct == 0:
                continue  # query not used by this metric
        chances.append(1 - comb(n - correct, k) / comb(n, k))
    return float(np.mean(chances))


def draw_example(query, matches, scores, filename, title):
    fig, axes = plt.subplots(1, 6, figsize=(15, 4.2))
    axes[0].imshow(crop_garment(load_image(query), query["box"]))
    axes[0].set_title(f"QUERY\n{query['item_id']}\n{query['category']}", fontsize=9)
    for rank, (ax, r, score) in enumerate(zip(axes[1:], matches, scores), 1):
        ok = r["item_id"] == query["item_id"]
        ax.imshow(crop_garment(load_image(r), r["box"]))
        ax.set_title(f"#{rank} {'CORRECT' if ok else 'WRONG'} ({score:.2f})\n{r['item_id']}\n{r['category']}",
                     fontsize=9, color="green" if ok else "red")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{LABEL}: {title}")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    queries, gallery = load_metadata("val_query"), load_metadata("val_gallery")
    query_ids = [r["item_id"] for r in queries]
    gallery_ids = [r["item_id"] for r in gallery]

    similarity = histogram_intersection(features(queries), features(gallery))
    ranking = rank_gallery(similarity)
    standard = recall_at_k(ranking, query_ids, gallery_ids, KS)
    cross, cross_queries = cross_variant_recall_at_k(
        similarity, query_ids, [r["variant"] for r in queries],
        gallery_ids, [r["variant"] for r in gallery], KS)

    print(f"{LABEL}\n{len(queries)} queries, {len(gallery)} gallery images, {len(set(gallery_ids))} items")
    with open(OUT / "baseline_recall.csv", "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["system", "metric", "queries", "k", "recall", "random_ranking"])
        for metric, recall, n in (("standard", standard, len(queries)), ("cross-variant", cross, cross_queries)):
            print(f"{metric}: {n} queries used")
            for k in KS:
                chance = random_recall(queries, gallery, k, metric == "cross-variant")
                print(f"  Recall@{k:<2} {recall[k]:.4f}  ({round(recall[k] * n)}/{n})   random ranking {chance:.4f}")
                out.writerow([LABEL, metric, n, k, f"{recall[k]:.4f}", f"{chance:.4f}"])

    # Rank of the first correct image, then one random query (fixed seed) per kind of result.
    first = (np.array(gallery_ids)[ranking] == np.array(query_ids)[:, None]).argmax(axis=1) + 1
    kinds = [
        ("example_1_success.png", "correct at rank 1", first == 1),
        ("example_2_partial.png", "first correct at rank 2 to 5", (first >= 2) & (first <= 5)),
        ("example_3_failure.png", "failure, nothing correct in the top 5", first > 5),
    ]
    rng = random.Random(42)
    for filename, title, mask in kinds:
        q = rng.choice(np.flatnonzero(mask).tolist())
        top = ranking[q, :5]
        draw_example(queries[q], [gallery[g] for g in top], similarity[q, top], filename, title)
        print(f"\n{title} (first correct at rank {first[q]}), saved outputs/stage1/{filename}")
        print(f"  query {queries[q]['path']}")
        for rank, g in enumerate(top, 1):
            ok = "correct" if gallery_ids[g] == query_ids[q] else "wrong"
            print(f"  #{rank} {ok:7} {similarity[q, g]:.3f} {gallery[g]['path']}")


if __name__ == "__main__":
    main()
