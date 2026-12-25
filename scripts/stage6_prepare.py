"""Cut out all garment crops for the CNN and store them in one file, data/features/stage6_crops.zip.

Sets: train (no tuning and no validation item), tune_query, tune_gallery, val_query, val_gallery,
and val_query_auto (the validation queries with the automatic crop instead of the annotated box).
Official query/gallery photos are never read.

Run from the project root, on the computer with the dataset:
    python -u scripts/stage6_prepare.py
"""
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.crop import crop_garment
from stylematch.crops import write_crops
from stylematch.data import load_image, load_metadata, load_tuning, load_vocabulary_data
from stylematch.pipeline import automatic_box, load_settings

FILE = ROOT / "data" / "features" / "stage6_crops.zip"


def parts():
    tune_query, tune_gallery = load_tuning()
    sets = {"train": load_vocabulary_data(), "tune_query": tune_query, "tune_gallery": tune_gallery,
            "val_query": load_metadata("val_query"), "val_gallery": load_metadata("val_gallery")}
    for name, records in sets.items():
        print(f"{name}: {len(records)} crops", flush=True)
        for r in records:
            yield name, r, crop_garment(load_image(r), r["box"])

    print("val_query_auto: the same queries, automatic crop", flush=True)
    method = load_settings()["automatic_crop"]
    for r in sets["val_query"]:
        image = load_image(r)
        yield "val_query_auto", r, crop_garment(image, automatic_box(image, method)[0])


if __name__ == "__main__":
    start = time.time()
    FILE.parent.mkdir(parents=True, exist_ok=True)
    unfinished = FILE.with_suffix(".part")
    rows = write_crops(unfinished, parts())
    unfinished.replace(FILE)  # the final name appears only when the file is complete
    print(dict(Counter(r["set"] for r in rows)))
    print(f"saved {FILE.name}, {FILE.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s")
