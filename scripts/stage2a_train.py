"""Train the garment-type classifier (HOG + linear SVM), round 2.

1. On the 600-item train split: compare stretching the crop with padding it to a square.
2. On the full development-training set: choose C, then train the final model.
Cross-validation is always grouped by item_id, so photos of one item are never in
both the fitting part and the scoring part. The validation items are not opened
here; see stage2a_evaluate.py.

Run from the project root:
    python scripts/stage2a_train.py
"""
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.garment_type import hog_features, load_full_labelled, load_labelled

OUT = ROOT / "outputs" / "stage2a"
MODEL = ROOT / "models" / "garment_type_hog_svm.joblib"
CELL = 16                              # HOG cell size, chosen in round 1
C_ROUND_1 = 3e-4                       # used for the stretch/pad comparison
C_VALUES = (3e-5, 1e-4, 3e-4, 1e-3)    # smaller C = simpler model
JOBS = 6                               # models trained in parallel


def make_model(C):
    """The scaler is inside the pipeline, so it is fitted on the fitting folds only.

    dual=True and dual=False gave the same macro F1 on one fold; True was twice as fast.
    """
    svm = LinearSVC(C=C, class_weight="balanced", dual=True, max_iter=5000, random_state=0)
    return make_pipeline(StandardScaler(), svm)


def fold_score(X, labels, fit, score, C):
    """Macro F1 on one fold for a model trained on the other folds."""
    model = make_model(C).fit(X[fit], labels[fit])
    return f1_score(labels[score], model.predict(X[score]), average="macro")


def describe(name, records):
    """Print items and images per class; return labels and item ids as arrays."""
    labels = np.array([r["label"] for r in records])
    groups = np.array([r["item_id"] for r in records])
    images = Counter(labels)
    items = Counter(label for label, _ in set(zip(labels, groups)))
    print(f"\n{name}: {len(set(groups))} items, {len(records)} images, {len(images)} classes")
    for c in sorted(images):
        print(f"  {c:20} {items[c]:5} items {images[c]:6} images")
    return labels, groups


def grouped_folds(labels, groups, n):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=0).split(labels, labels, groups))


def main():
    start = time.time()
    results = []

    records = load_labelled(["train"])
    labels, groups = describe("600-item train split", records)
    folds = grouped_folds(labels, groups, 5)
    print("\nstretch or pad (5 folds), macro F1:", flush=True)
    means = {}
    for pad in (False, True):
        X = hog_features(records, CELL, pad)
        f1 = np.array(Parallel(n_jobs=5)(delayed(fold_score)(X, labels, *fold, C_ROUND_1) for fold in folds))
        name = "pad" if pad else "stretch"
        means[pad] = f1.mean()
        results.append(["600 items", name, C_ROUND_1, f"{f1.mean():.4f}", f"{f1.std():.4f}"])
        print(f"  {name:8} {f1.mean():.4f} +/- {f1.std():.4f}   folds {np.round(f1, 3)}", flush=True)
    pad = means[True] > means[False]
    print(f"kept: {'pad' if pad else 'stretch'}")

    records = load_full_labelled()
    labels, groups = describe("full development-training set", records)
    X = hog_features(records, CELL, pad)
    print(f"HOG features ready after {time.time() - start:.0f} s", flush=True)

    folds = grouped_folds(labels, groups, 3)
    tasks = [(C, f) for C in sorted(C_VALUES, reverse=True) for f in range(3)]  # slowest first
    f1 = Parallel(n_jobs=JOBS, verbose=10)(delayed(fold_score)(X, labels, *folds[f], C) for C, f in tasks)
    print("\nC search (3 folds), macro F1:")
    best_C, best = None, -1
    for C in C_VALUES:
        scores = np.array([s for s, t in zip(f1, tasks) if t[0] == C])
        results.append(["full", "pad" if pad else "stretch", C, f"{scores.mean():.4f}", f"{scores.std():.4f}"])
        print(f"  C {C:g}  {scores.mean():.4f} +/- {scores.std():.4f}")
        if scores.mean() > best:
            best_C, best = C, scores.mean()

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cv_results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["train_set", "crop", "C", "macro_f1_mean", "macro_f1_std"], *results])

    print(f"\nchosen C {best_C:g}. Training on the full development-training set.", flush=True)
    model = make_model(best_C).fit(X, labels)
    print(f"accuracy on the training images themselves: {model.score(X, labels):.4f}")
    joblib.dump({"model": model, "cell": CELL, "pad": bool(pad), "C": best_C,
                 "majority_class": Counter(labels).most_common(1)[0][0]}, MODEL)
    print(f"saved {MODEL.relative_to(ROOT).as_posix()} after {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
