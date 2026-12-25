"""Query size: how to bring a query crop to the size of the catalogue crops.

1. On 200 tuning queries, which crops to resize (longer than `limit`) and to which `side`.
   175 is the median training crop, 256 the full width of a catalogue photo.
2. On 200 validation queries, with the kept setting: normal photos before and after the
   change, and the same photos enlarged 4x and 10x.

Run from the project root:
    python -u scripts/stage5b_query_size.py tune      (saves the setting)
    python -u scripts/stage5b_query_size.py validate
"""
import csv
import random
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
from stylematch import pipeline
from stylematch.crop import crop_garment, widen_box
from stylematch.data import load_full_training, load_image, load_metadata, load_tuning
from stylematch.search import both_recalls

print = partial(print, flush=True)
OUT = ROOT / "outputs" / "stage5b"
OUT.mkdir(parents=True, exist_ok=True)
QUERIES = 200


def median_crop_side():
    """Median longer side of the crops of the training items, in pixels."""
    boxes = [widen_box(r["box"], 256) for r in load_full_training()]
    return int(np.median([max(x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]))


def rank_one(record, enlarge, automatic, limit, side, catalogue):
    """Scores of all catalogue photos for one query photo that is first enlarged."""
    cv2.setNumThreads(1)  # the workers already use all cores
    image, box = load_image(record), record["box"]
    if enlarge > 1:
        image = cv2.resize(image, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
        box = tuple(v * enlarge for v in box)
    if automatic:
        box = pipeline.automatic_box(image, pipeline.load_settings()["automatic_crop"])[0]
    crop = crop_garment(image, box)
    if side:
        crop = pipeline.fit_query(crop, limit, side)
    order = pipeline.rank_photos(crop, catalogue)[0]
    position = np.empty(len(order))
    position[order] = np.arange(len(order))
    return -position  # best photo first


def measure(pool, queries, catalogue, enlarge, automatic, limit, side):
    gallery = joblib.load(pipeline.STORE / f"{catalogue}.joblib")["records"]
    scores = np.array(pool(delayed(rank_one)(r, enlarge, automatic, limit, side, catalogue) for r in queries))
    standard, cross, _ = both_recalls(scores, queries, gallery, (1, 10))
    return [standard[1], standard[10], cross[1], cross[10]]


def show(name, values, start):
    print(f"  {name:48} standard R@1 {values[0]:.3f} R@10 {values[1]:.3f}   cross-variant R@1 {values[2]:.3f} R@10 {values[3]:.3f}   {time.time() - start:.0f} s")


def tune(pool, start):
    queries = random.Random(42).sample(load_tuning()[0], QUERIES)
    side = median_crop_side()
    print(f"median training crop: {side} px\ntuning, annotated box")
    options = {"no resizing": (None, None), f"always to {side}": (0, side), f"above {side} to {side}": (side, side),
               "above 256 to 256": (256, 256), f"above 256 to {side}": (256, side)}
    rows, score = [], {}
    for name, (limit, new_side) in options.items():
        for enlarge in ((1,) if limit is None else (1, 4)):
            values = measure(pool, queries, "tune_gallery", enlarge, False, limit, new_side)
            show(f"{name}, photo {enlarge}x", values, start)
            rows.append([name, enlarge, *(f"{v:.4f}" for v in values)])
            score.setdefault(name, []).append((values[0] + values[3]) / 2)  # as in stage 4 and 5
    score = {n: float(np.mean(v)) for n, v in score.items() if n != "no resizing"}
    print("  mean score:", {n: round(v, 4) for n, v in score.items()})
    kept = max(score, key=score.get)
    pipeline.save_settings(query_limit=options[kept][0], query_side=options[kept][1])
    print(f"kept: {kept}")
    return "query_size_tuning.csv", ["setting", "enlarged"], rows


def validate(pool, start):
    queries = random.Random(42).sample(load_metadata("val_query"), QUERIES)
    settings = pipeline.load_settings()
    limit, side, rows = settings["query_limit"], settings["query_side"], []
    print(f"validation, crops longer than {limit} px are resized to {side} px")
    for crop, automatic in (("annotated box", False), ("automatic crop", True)):
        for name, enlarge, s in (("before: no resizing", 1, None), ("normal photo", 1, side), ("enlarged 4x", 4, side), ("enlarged 10x", 10, side)):
            values = measure(pool, queries, "val_gallery", enlarge, automatic, limit, s)
            show(f"{crop}, {name}", values, start)
            rows.append([crop, name, *(f"{v:.4f}" for v in values)])
    return "query_size.csv", ["crop", "query"], rows


def search_time():
    """Seconds of one search() in a process that does nothing else."""
    print("time of search(), median of 20 (seconds)")
    for enlarge in (1, 4, 10):
        for name, automatic in (("box given", False), ("full photo", True)):
            times = []
            for r in random.Random(0).sample(load_metadata("val_query"), 21):
                image = cv2.resize(load_image(r), None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
                t = time.perf_counter()
                pipeline.search(image, None if automatic else tuple(v * enlarge for v in r["box"]))
                times.append(time.perf_counter() - t)
            print(f"  {enlarge:2}x, {name:10} {np.median(times[1:]):.2f}   slowest {max(times[1:]):.2f}")


if __name__ == "__main__":
    begin, step = time.time(), {"tune": tune, "validate": validate}[sys.argv[1]]
    with Parallel(n_jobs=6) as workers:
        file, head, table = step(workers, begin)
    with open(OUT / file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([[*head, "standard_1", "standard_10", "cross_1", "cross_10"], *table])
    if step is validate:
        search_time()
    print(f"{time.time() - begin:.0f} s")
