"""How much do shared poses help? Cross-variant Recall@10 on validation, in two groups:

- another colour of the item exists in the gallery in the SAME view as the query (front, side, ...)
- other colours exist, but none in the same view

Run from the project root (after stage5_evaluate.py):
    python scripts/stage5_same_view.py
"""
import csv
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage5_evaluate import OUT, first_correct_rank, truth
from stylematch.pipeline import STORE, load_catalogue
from stylematch.search import similarities


def view(record):
    """02_1_front.jpg -> front"""
    return Path(record["path"]).stem.split("_")[-1]


def main():
    q, saved = joblib.load(STORE / "val_query.joblib"), joblib.load(STORE / "val_scores.joblib")
    g, index = load_catalogue()
    queries, gallery = q["records"], g["records"]
    item, own = truth(queries, gallery)
    other = item & ~own
    same_view = np.array([[view(a) == view(b) for b in gallery] for a in queries])
    has_other, has_same = other.any(axis=1), (other & same_view).any(axis=1)
    groups = {"another colour from the same view": has_other & has_same, "no other colour from the same view": has_other & ~has_same}

    parts = similarities(q, g, index)
    systems = {"Colour": parts["color"], "HOG": parts["hog"], "Edges": parts["edges"], "SIFT words": parts["bovw"],
               "Combination": saved["combination"], "Combination + RANSAC": saved["with_ransac"]}
    rows = []
    print(f"{'cross-variant Recall@1 / @10':28}" + "".join(f"{name} (n={keep.sum()})".rjust(46) for name, keep in groups.items()))
    for system, scores in systems.items():
        rank = first_correct_rank(scores, other, own)
        values = [(np.mean(rank[keep] == 1), np.mean(rank[keep] <= 10)) for keep in groups.values()]
        rows += [[system, name, int(keep.sum()), f"{a:.4f}", f"{b:.4f}"] for (name, keep), (a, b) in zip(groups.items(), values)]
        print(f"{system:28}" + "".join(f"{a:.4f} / {b:.4f}".rjust(46) for a, b in values))
    with open(OUT / "same_view.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["system", "group", "queries", "recall_1", "recall_10"], *rows])


if __name__ == "__main__":
    main()
