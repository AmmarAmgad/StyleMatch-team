"""Report stage 5 on validation. Every choice was made on the tuning set before.

Run from the project root (after stage5_tune.py and stage5_region.py):
    python -u scripts/stage5_evaluate.py
"""
import csv
import random
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage5_region import describe_automatic
from stylematch import pipeline
from stylematch.bovw import InvertedIndex
from stylematch.crop import widen_box
from stylematch.data import load_image, load_metadata
from stylematch.pipeline import STORE, count_inliers_many, gather, load_model, load_settings
from stylematch.search import both_recalls, combine, make_shortlist, rerank, similarities

print = partial(print, flush=True)
OUT = ROOT / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
KS = (1, 5, 10, 20)


def run(pool, q, gallery, index, settings):
    """Scores without and with RANSAC, the shortlists and the inliers."""
    model = load_model()
    parts = similarities(q, gallery, index)
    combined = combine(parts, model["scaling"], model["weights"])
    shortlists = [make_shortlist(c, w, settings["shortlist"], settings["join"]) for c, w in zip(combined, parts["bovw"])]
    inliers = count_inliers_many(pool, q, "val_gallery", shortlists, settings)
    new = np.array([rerank(c, s, n, settings["weight"]) for c, s, n in zip(combined, shortlists, inliers)])
    return combined, new, shortlists, inliers


def truth(queries, gallery):
    """Which gallery photos show the same item, and which of these the same colour variant."""
    item = np.array([[q["item_id"] == g["item_id"] for g in gallery] for q in queries])
    variant = np.array([[q["variant"] == g["variant"] for g in gallery] for q in queries])
    return item, item & variant


def first_correct_rank(scores, correct, ignored):
    """Rank of the first correct photo of each query (0 if there is none)."""
    order = np.argsort(-np.where(ignored, -np.inf, scores), axis=1, kind="stable")
    hit = np.take_along_axis(correct, order, axis=1)
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)


def middle_keypoints(points, box):
    """Keypoints in the middle half of the crop (width and height), away from its border."""
    width, height = box[2] - box[0], box[3] - box[1]
    x, y = points[:, 0] / width, points[:, 1] / height
    return int(((x > 0.25) & (x < 0.75) & (y > 0.25) & (y < 0.75)).sum())


def count_middle(data):
    return np.array([middle_keypoints(p, widen_box(r["box"], 256)) for p, r in zip(data["keypoints"], data["records"])])


def main():
    start, rows = time.time(), []
    settings = load_settings()
    print(settings)
    q, g = (joblib.load(STORE / f"{s}.joblib") for s in ("val_query", "val_gallery"))
    queries, gallery = q["records"], g["records"]
    index = InvertedIndex(g["bovw"])
    item, own = truth(queries, gallery)

    def report(name, scores, keep=None):
        i = np.arange(len(queries)) if keep is None else np.flatnonzero(keep)
        standard, cross, used = both_recalls(scores[i], [queries[j] for j in i], gallery, KS)
        for metric, values, n in (("standard", standard, len(i)), ("cross-variant", cross, used)):
            rows.append([name, metric, n, *(f"{values[k]:.4f}" for k in KS)])
            print(f"  {name:44} {metric:13} n={n:5}" + "".join(f"  R@{k} {values[k]:.4f}" for k in KS))

    with Parallel(n_jobs=6) as pool:
        combined, new, shortlists, inliers = run(pool, q, g, index, settings)
        joblib.dump({"combination": combined, "with_ransac": new}, STORE / "val_scores.joblib", compress=1)
        print(f"\nannotated boxes, {time.time() - start:.0f} s")
        report("without RANSAC", combined)
        report("with RANSAC", new)

        listed = np.zeros_like(item)
        for i, s in enumerate(shortlists):
            listed[i, s] = True
        other = item & ~own
        used = other.any(axis=1)
        print(f"  correct item in the shortlist: standard {(listed & item).any(axis=1).mean():.4f}, "
              f"cross-variant {(listed & other).any(axis=1)[used].mean():.4f}")
        for metric, correct, ignored in (("standard", item, np.zeros_like(own)), ("cross-variant", other, own)):
            before, after = (first_correct_rank(s, correct, ignored) for s in (combined, new))
            print(f"  {metric}: first correct photo moved up for {(after < before).sum()} queries, down for {(after > before).sum()}, "
                  f"same for {((after == before) & (before > 0)).sum()}; top 1 gained {((after == 1) & (before > 1)).sum()}, lost {((after > 1) & (before == 1)).sum()}")

        limit = float(np.median(count_middle(joblib.load(STORE / "tune_query.joblib"))))
        printed = count_middle(q) > limit
        print(f"\nprinted / plain: more than {limit:.0f} keypoints in the middle of the crop (tuning median) = printed")
        for name, keep in (("printed", printed), ("plain", ~printed)):
            report(f"{name}, without RANSAC", combined, keep)
            report(f"{name}, with RANSAC", new, keep)

        print(f"\nend to end: full photo, automatic crop = {settings['automatic_crop']}")
        records = load_metadata("val_query")
        found = pool(delayed(describe_automatic)(r, settings["automatic_crop"]) for r in records)
        print(f"  routes {dict(Counter(f[1] for f in found))}, {time.time() - start:.0f} s")
        automatic, automatic_new, _, _ = run(pool, gather([f[0] for f in found]), g, index, settings)
        report("automatic crop, without RANSAC", automatic)
        report("automatic crop, with RANSAC", automatic_new)

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["system", "metric", "queries", *(f"recall_{k}" for k in KS)], *rows])

    # Time of search() in one process, with an annotated box and with the full photo.
    sample = random.Random(0).sample(records, 31)
    times = {"box given": [], "full photo": [], "RANSAC part": []}
    for r in sample:
        image = load_image(r)
        for name, box in (("box given", r["box"]), ("full photo", None)):
            t = time.perf_counter()
            pipeline.search(image, box)
            times[name].append(time.perf_counter() - t)
        i = queries.index(next(x for x in queries if x["path"] == r["path"]))
        t = time.perf_counter()
        pipeline.count_inliers(q["keypoints"][i], q["descriptors"][i], g, shortlists[i], settings["ratio"], settings["threshold"])
        times["RANSAC part"].append(time.perf_counter() - t)
    print("\ntime of one search over 1,406 photos, median of 30 (seconds): "
          + ", ".join(f"{n} {np.median(v[1:]):.2f}" for n, v in times.items()))
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
