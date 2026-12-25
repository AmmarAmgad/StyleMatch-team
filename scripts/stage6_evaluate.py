"""Compare the classical system, the pretrained ResNet and the fine-tuned ResNet on validation.

Nothing is chosen here. The classical numbers are read from results/ (measured in stages 1 to 5
on the same photos). Also repeats the rotation and resize test of stage 5 with both networks.

Run from the project root (after stage6_train.py):
    python -u scripts/stage6_evaluate.py --crops data/features/stage6_crops.zip --out outputs/stage6
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage5_robustness import CHANGES, change
from stylematch.cnn import GarmentNet, device, embed, load_finetuned
from stylematch.crops import Crops
from stylematch.retrieval import rank_gallery, recall_at_k
from stylematch.search import both_recalls

KS = (1, 5, 10, 20)
QUERIES, CROSS_QUERIES = 1262, 750  # validation, as in the classical results
COLOURS = {"Colour histogram": "#8a949c", "Classical": "#1d4fa3", "ResNet, pretrained": "#e39a2d", "ResNet, fine-tuned": "#c8321f"}


def read(name):
    with open(ROOT / "results" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classical_rows():
    """The finished classical results in the format of this script."""
    names = {"with RANSAC": ("Classical", "annotated box"), "automatic crop, with RANSAC": ("Classical", "automatic crop"),
             "Colour": ("Colour histogram", "annotated box")}
    rows = []
    for r in read("stage4/results.csv") + read("stage5/results.csv"):
        if r["system"] in names:
            used = QUERIES if r["metric"] == "standard" else CROSS_QUERIES
            rows.append([*names[r["system"]], r["metric"], used, *(float(r[f"recall_{k}"]) for k in KS)])
    return rows


def measure(net, name, query_sets, gallery):
    """Standard and cross-variant Recall@K of one network, for each kind of crop."""
    rows, g = [], embed(net, gallery)
    for crop, queries in query_sets.items():
        standard, cross, used = both_recalls(embed(net, queries) @ g.T, queries.records, gallery.records, KS)
        rows.append([name, crop, "standard", len(queries), *standard.values()])
        rows.append([name, crop, "cross-variant", used, *cross.values()])
    return rows, g


def robustness(net, queries, gallery, g):
    """Recall@1 and @10 with turned or resized queries: the same 200 queries as in stage 5."""
    chosen = np.random.default_rng(42).choice(len(queries), min(200, len(queries)), replace=False)
    crops, items = [queries[i] for i in chosen], [queries.records[i]["item_id"] for i in chosen]
    for label, angle, scale in CHANGES:
        similarity = embed(net, (change(c, angle, scale) for c in crops)) @ g.T
        yield label, recall_at_k(rank_gallery(similarity), items, [r["item_id"] for r in gallery.records], (1, 10))


def write(path, header, rows):
    rows = [[f"{v:.4f}" if isinstance(v, float) else v for v in row] for row in rows]
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


def results_chart(rows, path):
    """Bars for the annotated box: one panel per metric."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, metric in zip(axes, ("standard", "cross-variant")):
        shown = [r for r in rows if r[1] == "annotated box" and r[2] == metric]
        width = 0.8 / len(shown)
        for i, r in enumerate(shown):
            bars = ax.bar(np.arange(len(KS)) + (i - (len(shown) - 1) / 2) * width, r[4:], width * 0.92, color=COLOURS[r[0]], label=r[0])
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.set_xticks(range(len(KS)), [f"Recall@{k}" for k in KS])
        ax.set_title(f"{metric.capitalize()} ({shown[0][3]} queries)", loc="left")
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def robustness_chart(rows, path):
    """Recall@1 for every change of the query."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = [c[0] for c in CHANGES]
    names = list(dict.fromkeys(r[1] for r in rows))
    for name, marker in zip(names, "sD^"):
        value = {r[0]: float(r[2]) for r in rows if r[1] == name}
        for part in (range(5), range(5, 7)):  # rotations and sizes are separate scales: do not join them
            ax.plot(part, [value[labels[i]] for i in part], color=COLOURS[name], marker=marker, linewidth=2,
                    label=name if part[0] == 0 else None)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1)
    ax.set_title("Standard Recall@1, rotated or resized queries", loc="left")
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crops", type=Path, default=ROOT / "data" / "features" / "stage6_crops.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "stage6")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    queries, gallery = Crops(args.crops, "val_query"), Crops(args.crops, "val_gallery")
    query_sets = {"annotated box": queries, "automatic crop": Crops(args.crops, "val_query_auto")}
    networks = {"ResNet, pretrained": GarmentNet(pretrained=True).to(device()), "ResNet, fine-tuned": load_finetuned()[0]}
    rows, turned = [], []
    for name, net in networks.items():
        new, g = measure(net, name, query_sets, gallery)
        rows += new
        turned += [[label, name, r[1], r[10]] for label, r in robustness(net, queries, gallery, g)]

    # The stored classical numbers are comparable only if these are the same validation photos.
    if (rows[0][3], rows[1][3], len(gallery)) == (QUERIES, CROSS_QUERIES, 1406):
        rows = classical_rows() + rows
        turned = [[r["query"], "Classical", float(r["recall_1"]), float(r["recall_10"])]
                  for r in read("stage5/robustness.csv") if r["system"] == "Combination + RANSAC"] + turned
    else:
        print("WARNING: this is not the validation set of README.md, so the classical results are left out.")

    write(args.out / "results.csv", ["system", "crop", "metric", "queries", *(f"recall_{k}" for k in KS)], rows)
    write(args.out / "robustness.csv", ["query", "system", "recall_1", "recall_10"], turned)
    results_chart(rows, args.out / "results_chart.png")
    robustness_chart(turned, args.out / "robustness.png")
    for r in rows:
        print(f"{r[0]:20} {r[1]:15} {r[2]:14} {r[3]:5}  " + "  ".join(f"@{k} {v:.4f}" for k, v in zip(KS, r[4:])))
    print("\nRotated or resized queries, Recall@1 / @10")
    for r in turned:
        print(f"{r[0]:9} {r[1]:20} {r[2]:.3f} / {r[3]:.3f}")


if __name__ == "__main__":
    main()
