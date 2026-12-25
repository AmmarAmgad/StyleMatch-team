"""Choose the automatic crop on the stage 4 tuning set: full photo in, no annotated box.

The gallery keeps its annotated boxes. The score is the usual tuning score, without RANSAC.

Run from the project root:
    python -u scripts/stage5_region.py
"""
import csv
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import joblib
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.bovw import InvertedIndex
from stylematch.crop import crop_garment
from stylematch.data import load_image, load_tuning
from stylematch.pipeline import STORE, automatic_box, describe, gather, load_model, save_settings
from stylematch.search import combine, objective, similarities

print = partial(print, flush=True)
OUT = ROOT / "outputs" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ("segmentation", "full region", "rectangle 0.4x0.6", "rectangle 0.5x0.7", "rectangle 0.5x0.9", "rectangle 0.65x0.9")


def describe_automatic(record, method):
    """Features of one full photo with the automatic crop, and the route taken."""
    image = load_image(record)
    box, route = automatic_box(image, method)
    return describe(crop_garment(image, box)), route


def main():
    start = time.time()
    model = load_model()
    queries, _ = load_tuning()
    g = joblib.load(STORE / "tune_gallery.joblib")
    index = InvertedIndex(g["bovw"])

    def score(q):
        return objective(combine(similarities(q, g, index), model["scaling"], model["weights"]), queries, g["records"])

    rows = [("annotated box", *score(joblib.load(STORE / "tune_query.joblib")))]
    print(f"{rows[0][0]:20} {rows[0][1]:.4f} (standard R@1 {rows[0][2]:.4f}, cross R@10 {rows[0][3]:.4f})")
    with Parallel(n_jobs=6) as pool:
        for method in METHODS:
            found = pool(delayed(describe_automatic)(r, method) for r in queries)
            rows.append((method, *score(gather([f[0] for f in found]))))
            print(f"{method:20} {rows[-1][1]:.4f} (standard R@1 {rows[-1][2]:.4f}, cross R@10 {rows[-1][3]:.4f})  "
                  f"{dict(Counter(f[1] for f in found))}  {time.time() - start:.0f} s")
    best = max(rows[1:], key=lambda r: r[1])[0]
    save_settings(automatic_crop=best)
    print(f"kept: {best}")
    with open(OUT / "region_tuning.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["crop", "score", "standard_recall_1", "cross_recall_10"], *rows])


if __name__ == "__main__":
    main()
