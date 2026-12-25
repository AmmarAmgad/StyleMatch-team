"""The demo catalogue of the web app, from official TRAINING items only.

- all validation gallery photos
- up to 2 photos of every other training item with a single category, front and flat-lay first
- no validation query photo, so these can be used as honest demo searches

Run from the project root ("build" needs only the files in models/ and data/):
    python -u scripts/stage5b_catalogue.py build
    python -u scripts/stage5b_catalogue.py report
"""
import csv
import hashlib
import os
import random
import sys
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import psutil
from joblib import Parallel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage4_evaluate import compute
from stage5b_query_size import OUT, QUERIES, measure
from stylematch import pipeline
from stylematch.data import load_full_training, load_image, load_metadata, photo_file

print = partial(print, flush=True)
NAME = "demo_catalogue"
FILE = pipeline.STORE / f"{NAME}.joblib"
FILE.parent.mkdir(parents=True, exist_ok=True)
VIEWS = ("front", "flat", "full", "side", "back", "additional")  # preferred first


def view(record):
    """02_1_front.jpg -> front"""
    return Path(record["path"]).stem.split("_")[-1]


def two_photos(records):
    """Up to 2 photos of one item: the first photo of its two most preferred views."""
    first = {}
    for r in sorted(records, key=lambda r: r["path"]):
        first.setdefault(view(r), r)
    return [first[v] for v in VIEWS if v in first][:2]


def file_hash(record):
    return hashlib.md5(photo_file(record["path"]).read_bytes()).hexdigest()


def choose_records():
    gallery, queries = load_metadata("val_gallery"), load_metadata("val_query")
    items = defaultdict(list)
    for r in load_full_training():  # contains no validation item and no official test item
        items[r["item_id"]].append(r)
    records = gallery + [r for item in sorted(items) for r in two_photos(items[item])]
    query_files = {file_hash(r) for r in queries}
    copies = [r for r in records if file_hash(r) in query_files]
    print(f"{len(copies)} catalogue photos are exact copies of a validation query photo and are left out")
    return [r for r in records if r not in copies]


def build():
    start = time.time()
    records = choose_records()
    print(f"{len(records)} photos of {len({r['item_id'] for r in records})} items, {time.time() - start:.0f} s")
    print("views", dict(Counter(view(r) for r in records)))
    with Parallel(n_jobs=6) as pool:
        data = compute(records, pipeline.load_model(), pool, keep_sift=True)
    joblib.dump(data, FILE)
    print(f"saved, {FILE.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s")


def report():
    begin, process, rows = time.time(), psutil.Process(os.getpid()), []

    def note(name, value):
        rows.append([name, value])
        print(f"  {name:52} {value}")

    before, start = process.memory_info().rss, time.perf_counter()
    records = pipeline.load_catalogue(NAME)[0]["records"]
    note("load time (s)", f"{time.perf_counter() - start:.1f}")
    note("memory of the catalogue (MB)", f"{(process.memory_info().rss - before) / 1e6:.0f}")
    note("file size (MB)", f"{FILE.stat().st_size / 1e6:.0f}")
    note("photos", len(records))
    note("items", len({r["item_id"] for r in records}))

    sample = random.Random(0).sample(load_metadata("val_query"), 31)
    for name, automatic in (("box given", False), ("full photo", True)):
        times = []
        for r in sample:
            image, t = load_image(r), time.perf_counter()
            pipeline.search(image, None if automatic else r["box"], catalogue=NAME)
            times.append(time.perf_counter() - t)
        note(f"search time, {name}, median of 30 (s)", f"{np.median(times[1:]):.2f}")

    queries, settings = random.Random(42).sample(load_metadata("val_query"), QUERIES), pipeline.load_settings()
    with Parallel(n_jobs=4) as pool:  # every worker holds the catalogue in memory
        for crop, automatic in (("annotated box", False), ("automatic crop", True)):
            values = measure(pool, queries, NAME, 1, automatic, settings["query_limit"], settings["query_side"])
            for metric, value in zip(("standard Recall@1", "standard Recall@10", "cross-variant Recall@1", "cross-variant Recall@10"), values):
                note(f"{crop}, {metric}", f"{value:.4f}")
    with open(OUT / "demo_catalogue.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["measure", "value"], *rows])
    print(f"{time.time() - begin:.0f} s")


if __name__ == "__main__":
    {"build": build, "report": report}[sys.argv[1]]()
