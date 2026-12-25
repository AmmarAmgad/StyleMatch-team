"""Choose the matching and re-ranking settings on the stage 4 tuning set.

1. Ratio, RANSAC threshold and weight of the inliers. Weight 0 = RANSAC is not used.
2. Shortlist: 50 from the combination, or 25 from it joined with 25 from SIFT words.
   Rule fixed beforehand: the joined list is kept only if it raises Recall@10 on rotated
   tuning queries and lowers the normal tuning score by no more than 0.005.

Run from the project root:
    python -u scripts/stage5_tune.py
"""
import csv
import sys
import time
from functools import partial
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage4_evaluate import compute
from stage5_robustness import rank_changed, recalls
from stylematch.bovw import InvertedIndex
from stylematch.data import load_tuning
from stylematch.matching import find_transformation, nearest_two
from stylematch.pipeline import STORE, count_inliers_many, load_gallery, load_model, save_settings
from stylematch.search import combine, make_shortlist, objective, rerank, similarities

print = partial(print, flush=True)
OUT = ROOT / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
SHORTLIST = 50
RATIOS = (0.7, 0.75, 0.8, 0.85)
THRESHOLDS = (3, 5, 8)                       # in crop pixels
WEIGHTS = (0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def inliers_for_all_settings(points, descriptors, shortlist):
    """Inliers of one query with its shortlist, for every ratio and threshold. The slow part, finding
    the two nearest descriptors, is done once per photo."""
    cv2.setNumThreads(1)  # the workers already use all cores
    g = load_gallery("tune_gallery")
    counts = np.zeros((len(shortlist), len(RATIOS), len(THRESHOLDS)), np.int32)
    for j, c in enumerate(shortlist):
        nearest, values = nearest_two(descriptors, g["descriptors"][c])
        for r, ratio in enumerate(RATIOS):
            a = np.flatnonzero(values < ratio)
            for t, threshold in enumerate(THRESHOLDS):
                counts[j, r, t] = find_transformation(points[a, :2], g["keypoints"][c][nearest[a], :2], threshold)[1].sum()
    return counts


def main():
    start = time.time()
    model = load_model()
    with Parallel(n_jobs=6) as pool:
        data = {}
        for name, records in zip(("tune_query", "tune_gallery"), load_tuning()):
            path = STORE / f"{name}.joblib"
            if not path.exists():
                joblib.dump(compute(records, model, pool, keep_sift=True), path, compress=1)
            data[name] = joblib.load(path)
        q, g = data["tune_query"], data["tune_gallery"]
        queries, gallery = q["records"], g["records"]
        index = InvertedIndex(g["bovw"])
        parts = similarities(q, g, index)
        combined = combine(parts, model["scaling"], model["weights"])
        print(f"tuning features ready, {time.time() - start:.0f} s")

        shortlists = [make_shortlist(s, None, SHORTLIST, False) for s in combined]
        inliers = []
        for i in range(0, len(queries), 220):
            inliers += pool(delayed(inliers_for_all_settings)(q["keypoints"][j], q["descriptors"][j], shortlists[j])
                            for j in range(i, min(i + 220, len(queries))))
            print(f"  verified {len(inliers)}/{len(queries)} queries, {time.time() - start:.0f} s")
        inliers = np.array(inliers)

        rows = []
        for r, ratio in enumerate(RATIOS):
            for t, threshold in enumerate(THRESHOLDS):
                for weight in WEIGHTS:
                    new = np.array([rerank(s, l, n, weight) for s, l, n in zip(combined, shortlists, inliers[:, :, r, t])])
                    rows.append((*objective(new, queries, gallery), ratio, threshold, weight))
        rows.sort(key=lambda x: (-x[0], x[5]))
        print("best settings: score (standard R@1, cross-variant R@10), ratio, threshold, weight")
        for row in rows[:6]:
            print(f"  {row[0]:.4f} ({row[1]:.4f}, {row[2]:.4f})  {row[3:]}")
        without = next(r for r in rows if r[5] == 0)
        print(f"  without RANSAC (weight 0): {without[0]:.4f} ({without[1]:.4f}, {without[2]:.4f})")
        for weight in WEIGHTS:
            b = max(r for r in rows if r[5] == weight)
            print(f"  best with weight {weight}: {b[0]:.4f} ({b[1]:.4f}, {b[2]:.4f}), ratio {b[3]}, threshold {b[4]}")
        with open(OUT / "tuning.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["score", "standard_recall_1", "cross_recall_10", "ratio", "threshold", "weight"], *rows])
        best = rows[0]
        settings = {"shortlist": SHORTLIST, "ratio": best[3], "threshold": best[4], "weight": best[5]}

        print(f"\njoined shortlist, {time.time() - start:.0f} s")
        shortlists = [make_shortlist(c, w, SHORTLIST, True) for c, w in zip(combined, parts["bovw"])]
        counted = count_inliers_many(pool, q, "tune_gallery", shortlists, settings)
        new = np.array([rerank(c, s, n, settings["weight"]) for c, s, n in zip(combined, shortlists, counted)])
        joined = objective(new, queries, gallery)
        print(f"  normal queries: combination list {best[0]:.4f}, joined list {joined[0]:.4f}, {time.time() - start:.0f} s")
        some = [queries[i] for i in np.random.default_rng(42).choice(len(queries), 200, replace=False)]
        rotated = {False: [], True: []}
        for angle in (15, 45, 90, 180):
            systems = rank_changed(pool, some, "tune_gallery", g, index, angle, 1, settings, (False, True))
            for join, name in ((False, "Combination + RANSAC"), (True, "Combination + RANSAC (joined shortlist)")):
                rotated[join].append(recalls(systems[name], some, g))
            a, b = rotated[False][-1], rotated[True][-1]
            print(f"  rotated {angle:3}: combination list R@1 {a[1]:.3f} R@10 {a[10]:.3f}, joined list R@1 {b[1]:.3f} R@10 {b[10]:.3f}, {time.time() - start:.0f} s")
        gain = np.mean([r[10] for r in rotated[True]]) - np.mean([r[10] for r in rotated[False]])
        settings["join"] = bool(gain > 0 and joined[0] >= best[0] - 0.005)
        print(f"  mean gain in rotated R@10 {gain:+.4f}, change of the normal score {joined[0] - best[0]:+.4f} -> join = {settings['join']}")
        save_settings(**settings)
        print(f"saved {settings}, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
