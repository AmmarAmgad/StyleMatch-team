"""How often is a photo of each match-strength label the correct item? 200 validation queries on the
demo catalogue, annotated boxes, 10 best items each. A check only: the limits stay as in stage 5A.

Run from the project root:
    python scripts/stage5b_match_strength.py
"""
import csv
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "stage5b"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from api.methods import CATALOGUE, match_strength
from stylematch.crop import widen_box
from stylematch.data import load_image, load_metadata
from stylematch.pipeline import search

shown, correct = Counter(), Counter()
for q in random.Random(42).sample(load_metadata("val_query"), 200):
    for r in search(load_image(q), widen_box(q["box"], 256), 10, CATALOGUE)["results"]:
        label = match_strength(r["inliers"])
        shown[label] += 1
        correct[label] += r["item_id"] == q["item_id"]
rows = [[label, shown[label], correct[label], f"{correct[label] / max(1, shown[label]):.3f}"] for label in ("strong", "medium", "weak", "none")]
for row in rows:
    print("{:7} shown {:5}  correct {:4}  share {}".format(*row))
with open(OUT / "match_strength.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["label", "shown", "correct", "share"], *rows])
