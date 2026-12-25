"""Make every choice of stage 4 on the tuning set and save the search model.

Vocabulary: descriptors from training images outside the tuning and validation items.
The validation items are not opened here.

Run from the project root:
    python scripts/stage4_tune.py
"""
import csv
import random
import sys
import time
from functools import partial
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.bovw import InvertedIndex, inverse_document_frequency, stack, tf_idf, train_words, word_counts
from stylematch.color import histogram_intersection
from stylematch.data import load_tuning, load_vocabulary_data
from stylematch.features import sift_features, simple_features
from stylematch.search import FEATURES, combine, objective

print = partial(print, flush=True)  # every line appears in the log at once
OUT = ROOT / "outputs" / "stage4"
MODEL = ROOT / "models" / "stage4_search.joblib"
ENLARGE = (1, 2)
VOCABULARY_SIZES = (500, 2000, 5000)
VOCABULARY_IMAGES = 4000
VOCABULARY_DESCRIPTORS = 100_000
STEP = 10  # weights are multiples of 1/10 and sum to 1


def bovw_option(enlarge, size, sample, vocabulary_sets, query_sets, gallery_sets, queries, gallery):
    """Train one vocabulary and score it on the tuning set."""
    start = time.time()
    words = train_words(sample, size)
    idf = inverse_document_frequency(stack([word_counts(d, words) for d in vocabulary_sets]))
    q, g = (tf_idf(stack([word_counts(d, words) for d in sets]), idf) for sets in (query_sets, gallery_sets))
    similarity = InvertedIndex(g).search(q)
    score = objective(similarity, queries, gallery)
    print(f"  enlarge {enlarge}x, {size:4} words: score {score[0]:.4f} (standard R@1 {score[1]:.4f}, "
          f"cross R@10 {score[2]:.4f})  {time.time() - start:.0f} s", flush=True)
    return score, words, idf, similarity


def main():
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    queries, gallery = load_tuning()
    vocabulary = load_vocabulary_data()
    print(f"tuning: {len(queries)} queries, {len(gallery)} gallery; vocabulary data: "
          f"{len({r['item_id'] for r in vocabulary})} items, {len(vocabulary)} images, {VOCABULARY_IMAGES} sampled")
    vocabulary = random.Random(42).sample(vocabulary, VOCABULARY_IMAGES)
    everything = queries + gallery + vocabulary
    nq, ng = len(queries), len(gallery)
    rows = []

    with Parallel(n_jobs=8) as pool:
        descriptors = {}
        for enlarge in ENLARGE:
            descriptors[enlarge] = [d for _, d in pool(delayed(sift_features)(r, enlarge) for r in everything)]
            n = np.array([len(d) for d in descriptors[enlarge][:nq + ng]])
            print(f"SIFT {enlarge}x, {len(n)} tuning crops: median {np.median(n):.0f} keypoints, "
                  f"fewer than 10 in {(n < 10).mean():.2%}, none in {(n == 0).sum()} crops", flush=True)
            rows.append(["keypoints", f"enlarge {enlarge}x", f"median {np.median(n):.0f}", f"under 10: {(n < 10).mean():.4f}", f"none: {(n == 0).sum()}"])
        simple = pool(delayed(simple_features)(r) for r in queries + gallery)
    print(f"features ready after {time.time() - start:.0f} s\nvocabularies:", flush=True)

    rng = np.random.default_rng(42)
    options, jobs = [], []
    for enlarge in ENLARGE:
        d = descriptors[enlarge]
        pooled = np.concatenate(d[nq + ng:])
        sample = pooled[rng.choice(len(pooled), min(VOCABULARY_DESCRIPTORS, len(pooled)), replace=False)]
        for size in VOCABULARY_SIZES:
            options.append((enlarge, size))
            jobs.append(delayed(bovw_option)(enlarge, size, sample, d[nq + ng:], d[:nq], d[nq:nq + ng], queries, gallery))
    results = Parallel(n_jobs=2)(jobs)  # k-means already uses several threads
    for option, (score, *_ ) in zip(options, results):
        print(f"  enlarge {option[0]}x, {option[1]:4} words: score {score[0]:.4f} (standard R@1 {score[1]:.4f}, cross R@10 {score[2]:.4f})")
        rows.append(["bovw", f"enlarge {option[0]}x, {option[1]} words", *(f"{v:.4f}" for v in score)])
    best = max(range(len(options)), key=lambda i: results[i][0][0])
    (enlarge, size), (_, words, idf, bovw) = options[best], results[best]
    print(f"kept: {enlarge}x, {size} words, {time.time() - start:.0f} s", flush=True)

    def table(name):
        values = np.array([s[name] for s in simple])
        return values[:nq], values[nq:]

    similarities = {"bovw": bovw}
    for name in ("hog", "edges"):
        q, g = table(name)
        similarities[name] = q @ g.T
    color = {}
    for name in ("color", "color_masked"):
        similarity = histogram_intersection(*table(name))
        score = objective(similarity, queries, gallery)
        color[name] = (score[0], similarity)
        rows.append(["color", name, *(f"{v:.4f}" for v in score)])
        print(f"{name:13} score {score[0]:.4f} (standard R@1 {score[1]:.4f}, cross R@10 {score[2]:.4f})")
    use_mask = color["color_masked"][0] > color["color"][0]
    similarities["color"] = color["color_masked" if use_mask else "color"][1]
    print(f"kept: colour {'inside our mask' if use_mask else 'of the whole crop'}")

    scaling = {f: (float(similarities[f].mean()), float(similarities[f].std())) for f in FEATURES}
    scored = []
    for parts in product(range(STEP + 1), repeat=len(FEATURES)):
        if sum(parts) == STEP:
            weights = {f: p / STEP for f, p in zip(FEATURES, parts)}
            scored.append((objective(combine(similarities, scaling, weights), queries, gallery), weights))
    scored.sort(key=lambda s: -s[0][0])
    print(f"{len(scored)} weight combinations, best:")
    for score, weights in scored[:5]:
        print(f"  {score[0]:.4f} (standard R@1 {score[1]:.4f}, cross R@10 {score[2]:.4f})  {weights}")
    rows += [["weights", str(weights), *(f"{v:.4f}" for v in score)] for score, weights in scored]
    for f in FEATURES:
        alone = next(s for s, w in scored if w[f] == 1)
        print(f"  {f} alone: {alone[0]:.4f} (standard R@1 {alone[1]:.4f}, cross R@10 {alone[2]:.4f})")

    with open(OUT / "tuning.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["choice", "option", "score", "standard_recall_1", "cross_recall_10"], *rows])
    joblib.dump({"enlarge": enlarge, "words": words, "idf": idf, "use_mask": bool(use_mask),
                 "scaling": scaling, "weights": scored[0][1]}, MODEL)
    print(f"saved {MODEL.relative_to(ROOT).as_posix()} after {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
