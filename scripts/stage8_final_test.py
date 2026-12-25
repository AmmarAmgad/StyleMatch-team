"""The final test: all systems on the official DeepFashion query and gallery photos. ONCE.

First practise on validation. It must repeat the numbers of README.md (sections 12 and 15):
    python -u scripts/stage8_final_test.py --set validation

Then, when every decision about both systems is fixed, the real test:
    python -u scripts/stage8_final_test.py --set official --everything-is-fixed

Systems: colour histogram, classical without and with RANSAC, pretrained ResNet, fine-tuned ResNet.
All use the annotated boxes and the same crop function. The queries are worked off in parts, and every
finished part is saved, so an interrupted test continues where it stopped. Nothing is chosen here.
"""
import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage4_evaluate import compute
from stylematch.bovw import InvertedIndex
from stylematch.cnn import GarmentNet, device, embed, load_finetuned
from stylematch.crop import crop_garment
from stylematch.data import INSHOP, load_image, load_metadata, read_list
from stylematch.pipeline import STORE, count_inliers_many, load_model, load_settings
from stylematch.search import both_recalls, combine, make_shortlist, rerank, similarities

KS = (1, 5, 10, 20)
SYSTEMS = ("Colour histogram", "Classical, no RANSAC", "Classical, RANSAC", "ResNet, pretrained", "ResNet, fine-tuned")


def official(split):
    """All official query or gallery records. Used by this script only."""
    boxes = {row[0]: tuple(int(v) for v in row[3:7]) for row in read_list("list_bbox_inshop.txt")}
    records = []
    for path, item, part in read_list("list_eval_partition.txt"):
        if part == split:
            _, gender, category, _, name = path.split("/")
            records.append({"path": path, "folder": INSHOP, "item_id": item, "variant": name[:2],
                            "gender": gender, "category": category, "box": boxes[path]})
    return records


def crops(records):
    return (crop_garment(load_image(r), r["box"]) for r in records)


def classical_scores(pool, queries, gallery, index, gallery_name):
    """Similarities of the three classical systems for some queries."""
    model, settings = load_model(), load_settings()
    q = compute(queries, model, pool, keep_sift=True)
    parts = similarities(q, gallery, index)
    combined = combine(parts, model["scaling"], model["weights"])
    shortlists = [make_shortlist(c, w, settings["shortlist"], settings["join"]) for c, w in zip(combined, parts["bovw"])]
    inliers = count_inliers_many(pool, q, gallery_name, shortlists, settings)
    verified = np.array([rerank(c, s, n, settings["weight"]) for c, s, n in zip(combined, shortlists, inliers)])
    return [parts["color"], combined, verified]


def count_hits(similarity, queries, gallery):
    """Numbers of successful queries instead of shares, so that the parts can be added up."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a part in which no query has another colour variant has no cross-variant mean
        standard, cross, used = both_recalls(similarity, queries, gallery, KS)
    return {"queries": len(queries), "used": used, "standard": [round(standard[k] * len(queries)) for k in KS],
            "cross": [round(cross[k] * used) if used else 0 for k in KS]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=("validation", "official"), required=True)
    parser.add_argument("--everything-is-fixed", action="store_true", help="needed for the official test")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "stage8")
    parser.add_argument("--part", type=int, default=500, help="queries per part")
    parser.add_argument("--jobs", type=int, default=2, help="processes; each holds the gallery in memory")
    args = parser.parse_args()
    if args.set == "official" and not args.everything_is_fixed:
        sys.exit("The official test is run once, after all decisions. Add --everything-is-fixed if that is true.")
    out = args.out / args.set
    if (out / "results.csv").exists():
        sys.exit(f"This test is already finished: {out / 'results.csv'}")
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    finetuned, model_id = load_finetuned()
    # Write down what is tested before testing. A continued test must use exactly the same.
    fixed = {"set": args.set, "part": args.part, "resnet_model_id": model_id, "classical_settings": load_settings(),
             "classical_weights": {k: float(v) for k, v in load_model()["weights"].items()}}
    note = out / "settings.json"
    if note.exists() and json.loads(note.read_text()) != fixed:
        sys.exit(f"The settings differ from those written in {note}. Do not mix two systems in one test.")
    note.write_text(json.dumps(fixed, indent=2))

    if args.set == "official":
        queries, gallery_records = official("query"), official("gallery")
    else:
        queries, gallery_records = load_metadata("val_query"), load_metadata("val_gallery")
    print(f"{len(queries)} queries, {len(gallery_records)} gallery photos", flush=True)

    networks = (GarmentNet(pretrained=True).to(device()), finetuned)
    embeddings = [embed(net, crops(gallery_records)) for net in networks]
    name = f"stage8_{args.set}"
    with Parallel(n_jobs=args.jobs) as pool:
        file = STORE / f"{name}.joblib"
        if not file.exists():
            STORE.mkdir(parents=True, exist_ok=True)
            joblib.dump(compute(gallery_records, load_model(), pool, keep_sift=True), file)
        gallery = joblib.load(file)
        assert [r["path"] for r in gallery["records"]] == [r["path"] for r in gallery_records], "the stored gallery is another one"
        index = InvertedIndex(gallery["bovw"])
        print(f"gallery ready, {time.time() - start:.0f} s", flush=True)

        parts = []
        for first in range(0, len(queries), args.part):
            saved = out / f"part_{first:05}.json"
            if not saved.exists():
                some = queries[first:first + args.part]
                scores = classical_scores(pool, some, gallery, index, name)
                scores += [embed(net, crops(some)) @ g.T for net, g in zip(networks, embeddings)]
                saved.write_text(json.dumps({s: count_hits(m, some, gallery_records) for s, m in zip(SYSTEMS, scores)}))
            parts.append(json.loads(saved.read_text()))
            print(f"  {min(first + args.part, len(queries))}/{len(queries)} queries, {time.time() - start:.0f} s", flush=True)

    rows = []
    for system in SYSTEMS:
        for metric, hits, number in (("standard", "standard", "queries"), ("cross-variant", "cross", "used")):
            total = sum(p[system][number] for p in parts)
            recalls = np.sum([p[system][hits] for p in parts], axis=0) / total
            rows.append([system, metric, total, *(f"{v:.4f}" for v in recalls)])
            print(f"{system:22} {metric:14} {total:6}  " + "  ".join(f"@{k} {v:.4f}" for k, v in zip(KS, recalls)))
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["system", "metric", "queries", *(f"recall_{k}" for k in KS)], *rows])


if __name__ == "__main__":
    main()
