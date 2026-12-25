"""Embeddings of the demo catalogue for the web app. The photos are the same as in the classical catalogue.

Run from the project root (after stage6_train.py, on the computer with the dataset):
    python -u scripts/stage6_catalogue.py
"""
import sys
import time
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage5b_catalogue import choose_records
from stylematch.cnn import CATALOGUE, embed, load_finetuned
from stylematch.crop import crop_garment
from stylematch.data import load_image

if __name__ == "__main__":
    start = time.time()
    records = choose_records()
    net, model_id = load_finetuned()
    embeddings = embed(net, (crop_garment(load_image(r), r["box"]) for r in records))
    records = [{k: r[k] for k in ("path", "item_id", "variant", "category")} for r in records]
    joblib.dump({"records": records, "embeddings": embeddings, "model_id": model_id}, CATALOGUE)
    print(f"{len(records)} photos, {CATALOGUE.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s")
