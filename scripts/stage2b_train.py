"""Train the person detector (HOG + linear SVM) on Penn-Fudan.

Training uses the 90 train images. C, the score threshold and the NMS setting are
chosen on the 30 validation images. The test images are not opened here.

Run from the project root:
    python scripts/stage2b_train.py
"""
import csv
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch import person

OUT = ROOT / "outputs" / "stage2b"
C_VALUES = (0.001, 0.01, 0.1)
NMS_VALUES = (0.3, 0.45)               # largest overlap allowed between two detections
THRESHOLDS = np.arange(-0.5, 2.01, 0.1)  # score needed to call a window a person
NEGATIVES_PER_IMAGE = 20
HARD_PER_IMAGE = 30
JOBS = 8


def positive_vectors(names):
    """Every clearly visible annotated person, and the mirrored copy.

    The people Penn-Fudan added later (tiny or heavily occluded) are not used as examples.
    """
    vectors = []
    for name in names:
        image, boxes = person.load_photo(name), person.load_boxes(name)[~person.load_added(name)]
        width = image.shape[1]
        for x1, y1, x2, y2 in map(person.box_to_window, boxes):
            vectors.append(person.window_vector(image, (x1, y1, x2, y2)))
            vectors.append(person.window_vector(image[:, ::-1], (width - x2, y1, width - x1, y2)))
    return np.array(vectors)


def random_negatives(names, rng):
    """Random windows of several sizes that touch no annotated person at all."""
    found = []
    for name in names:
        image, boxes = person.load_photo(name), person.load_boxes(name)
        image_h, image_w = image.shape[:2]
        count = tries = 0
        while count < NEGATIVES_PER_IMAGE and tries < 2000:
            tries += 1
            h = rng.uniform(80, min(image_h, 2 * image_w))
            x, y = rng.uniform(0, image_w - h / 2), rng.uniform(0, image_h - h)
            window = np.array([x, y, x + h / 2, y + h])
            if person.iou(window, boxes).max() == 0:
                found.append((name, window))
                count += 1
    return found


def false_detections(name, svm):
    """Windows the first model wrongly calls a person: HOG vectors and windows."""
    image, truth = person.load_photo(name), person.load_boxes(name)
    windows, scores, vectors = person.sliding_windows(image, svm, 0, with_vectors=True)
    boxes = person.windows_to_boxes(windows)
    wrong = [i for i in np.argsort(-scores) if person.iou(boxes[i], truth).max() < 0.3]
    if not wrong:
        return [], []
    keep = person.non_max_suppression(boxes[wrong], scores[wrong], 0.5)[:HARD_PER_IMAGE]
    return [vectors[wrong[k]] for k in keep], [(name, windows[wrong[k]]) for k in keep]


def fit(positives, negatives, C):
    X = np.concatenate([positives, negatives])
    y = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
    return LinearSVC(C=C, class_weight="balanced", max_iter=10000, random_state=0).fit(X, y)


def validation_matches(name, svm, max_iou):
    """Scores of all detections in one image, whether each is correct, number of people."""
    truth = person.load_boxes(name)
    boxes, scores = person.detect_people(person.load_photo(name), svm, THRESHOLDS[0], max_iou)
    return scores, person.match(boxes, scores, truth) >= 0, len(truth)


def contact_sheet(samples, filename, title):
    fig, axes = plt.subplots(5, 10, figsize=(11, 11))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, (x1, y1, x2, y2)) in zip(axes.flat, samples):
        image = person.load_photo(name)
        ax.imshow(image[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)])
        ax.set_title(name.replace("Ped000", " "), fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=110)
    plt.close(fig)


def main():
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    train, val = person.load_split("train"), person.load_split("val")

    positives = positive_vectors(train)
    negatives = random_negatives(train, rng)
    contact_sheet([negatives[i] for i in rng.choice(len(negatives), 50, replace=False)],
                  "negatives_sheet.png", "50 random background windows (train)")
    images = {name: person.load_photo(name) for name in train}
    negative_vectors = np.array([person.window_vector(images[n], w) for n, w in negatives])
    print(f"{len(positives)} positives (with mirrored copies), {len(negatives)} random negatives "
          f"from {len({n for n, _ in negatives})} images, {time.time() - start:.0f} s", flush=True)

    rows, best = [], None
    with Parallel(n_jobs=JOBS) as pool:
        for C in C_VALUES:
            t = time.time()
            first = fit(positives, negative_vectors, C)
            mined = pool(delayed(false_detections)(n, first) for n in train)
            hard = [v for vectors, _ in mined for v in vectors]
            hard_windows = [w for _, windows in mined for w in windows]
            all_negatives = np.concatenate([negative_vectors, hard]) if hard else negative_vectors
            final = fit(positives, all_negatives, C)
            print(f"\nC {C:g}: {len(hard)} hard negatives, trained twice", flush=True)
            for stage, svm in (("before hard negatives", first), ("after hard negatives", final)):
                for max_iou in NMS_VALUES:
                    found = pool(delayed(validation_matches)(n, svm, max_iou) for n in val)
                    scores = np.concatenate([f[0] for f in found])
                    correct = np.concatenate([f[1] for f in found])
                    people = sum(f[2] for f in found)
                    options = []
                    for threshold in THRESHOLDS:
                        tp, n = int(correct[scores > threshold].sum()), int((scores > threshold).sum())
                        options.append((2 * tp / (n + people), tp / n if n else 0, tp / people, threshold))
                    f1, precision, recall, threshold = max(options)
                    rows.append([C, stage, max_iou, f"{threshold:.1f}", f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"])
                    print(f"  {stage:22} NMS {max_iou}  threshold {threshold:4.1f}  "
                          f"precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}", flush=True)
                    if stage == "after hard negatives" and (best is None or f1 > best["f1"]):
                        best = {"f1": f1, "svm": svm, "C": C, "min_score": float(threshold), "max_iou": max_iou}
                        best_hard = hard_windows
            print(f"  {time.time() - t:.0f} s", flush=True)

    with open(OUT / "validation_search.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["C", "model", "nms_iou", "threshold", "precision", "recall", "f1"], *rows])
    if best_hard:
        chosen = rng.choice(len(best_hard), min(50, len(best_hard)), replace=False)
        contact_sheet([best_hard[i] for i in chosen], "hard_negatives_sheet.png", "Hard negatives: false detections of the first model (train)")
    person.MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(best, person.MODEL)
    print(f"\nchosen: C {best['C']:g}, threshold {best['min_score']:.1f}, NMS {best['max_iou']}. "
          f"Saved {person.MODEL.relative_to(ROOT).as_posix()} after {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
