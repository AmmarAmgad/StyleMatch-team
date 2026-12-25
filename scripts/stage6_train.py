"""Fine-tune ResNet-18 on the training items, with different augmentations. Best with a GPU (Google Colab).

The network learns to answer "which of the training items is this?". Afterwards the classifier
is thrown away and the 512 numbers before it are used for the search.

After every epoch the tuning set is searched. The best epoch of the best run becomes the final model.
Validation is not touched here. A finished run is skipped when the script is started again.

Run from the project root (paths can be changed, for example to a Google Drive folder):
    python -u scripts/stage6_train.py --crops data/features/stage6_crops.zip --out outputs/stage6
"""
import argparse
import csv
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.cnn import MODEL, GarmentNet, device, embed, square, to_input
from stylematch.crops import Crops
from stylematch.search import objective

# The three runs: which changes are applied to the training photos.
RUNS = {
    "small_rotation": {"degrees": 15, "colour": False},
    "small_rotation_colour": {"degrees": 15, "colour": True},
    "full_rotation_colour": {"degrees": 180, "colour": True},
}
TEMPERATURE = 0.05  # makes the differences between the class scores larger (Zhai and Wu, 2018)
COLUMNS = ("run", "epoch", "loss", "tuning_score", "standard_recall_1", "cross_variant_recall_10", "seconds")


def augmentation(degrees, colour):
    """Random 2D transformations, new ones every time a photo is seen. New corners become white."""
    steps = [
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees, translate=(0.1, 0.1), scale=(0.8, 1.2), fill=255,
                                interpolation=transforms.InterpolationMode.BILINEAR),
    ]
    if colour:  # so that the network cannot rely on colour alone
        steps += [transforms.ColorJitter(0.3, 0.3, 0.3, 0.1), transforms.RandomGrayscale(0.2)]
    return transforms.Compose(steps)


class TrainingData(Dataset):
    """Augmented crops with their class number. Every training item is one class."""

    def __init__(self, crops, change):
        self.crops, self.change = crops, change
        items = sorted({r["item_id"] for r in crops.records})
        number = {item: n for n, item in enumerate(items)}
        self.labels = [number[r["item_id"]] for r in crops.records]
        self.classes = len(items)

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.change(square(self.crops[i])))), self.labels[i]


def tuning_score(net, queries, gallery):
    """Mean of standard Recall@1 and cross-variant Recall@10, the rule used for every choice since stage 4."""
    similarity = embed(net, queries) @ embed(net, gallery).T
    return objective(similarity, queries.records, gallery.records)


def train(name, options, args, queries, gallery):
    """One run. Saves the epoch with the best tuning score and returns the log."""
    torch.manual_seed(42)
    where = device()
    data = TrainingData(Crops(args.crops, "train"), augmentation(**options))
    loader = DataLoader(data, args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                        pin_memory=where.type == "cuda", persistent_workers=args.workers > 0)
    net = GarmentNet(pretrained=True).to(where)
    classifier = nn.Linear(net.size, data.classes, bias=False).to(where)
    # The pretrained layers are changed carefully, the new classifier can learn faster.
    optimizer = torch.optim.AdamW([{"params": net.parameters(), "lr": args.lr},
                                   {"params": classifier.parameters(), "lr": 10 * args.lr}], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(loader))
    scaler = torch.amp.GradScaler(enabled=where.type == "cuda")  # mixed precision: faster, less memory

    log, best, start = [], -1, time.time()
    print(f"\n{name}: {len(data)} photos, {data.classes} items, {options}, {where}", flush=True)
    score, r1, c10 = tuning_score(net, queries, gallery)
    log.append([name, 0, "", score, r1, c10, 0])
    print(f"  before training      score {score:.4f}  R@1 {r1:.4f}  cross R@10 {c10:.4f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        net.train()
        losses = []
        for images, labels in loader:
            images, labels = images.to(where, non_blocking=True), labels.to(where, non_blocking=True)
            with torch.autocast(where.type, enabled=where.type == "cuda"):
                embeddings = net(to_input(images))
            # Cosine similarity of every photo with every class, then the usual cross-entropy.
            classes = F.normalize(classifier.weight)
            loss = F.cross_entropy(embeddings.float() @ classes.T / TEMPERATURE, labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.item())

        score, r1, c10 = tuning_score(net, queries, gallery)
        log.append([name, epoch, float(np.mean(losses)), score, r1, c10, round(time.time() - start)])
        print(f"  epoch {epoch:2}  loss {np.mean(losses):.3f}  score {score:.4f}  R@1 {r1:.4f}  "
              f"cross R@10 {c10:.4f}  {time.time() - start:.0f} s", flush=True)
        if score > best:
            best = score
            torch.save({"network": net.state_dict(), "model_id": uuid.uuid4().hex, "run": name, "epoch": epoch,
                        "tuning_score": float(score)}, args.out / f"{name}.unfinished")

    with open(args.out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([COLUMNS, *log])
    (args.out / f"{name}.unfinished").replace(args.out / f"{name}.pth")  # now the run counts as finished


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crops", type=Path, default=ROOT / "data" / "features" / "stage6_crops.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "stage6")
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64, help="use 32 on a 4 GB card")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    queries, gallery = Crops(args.crops, "tune_query"), Crops(args.crops, "tune_gallery")
    for name in args.runs:
        if (args.out / f"{name}.pth").exists():
            print(f"{name} is already finished, skipped")
        else:
            train(name, RUNS[name], args, queries, gallery)

    # Choose the final model on the tuning set, and put all logs into one table.
    rows, scores = [], {}
    for name in args.runs:
        with open(args.out / f"{name}.csv", newline="", encoding="utf-8") as f:
            rows += list(csv.reader(f))[1:]
        scores[name] = torch.load(args.out / f"{name}.pth", map_location="cpu", weights_only=True)["tuning_score"]
    with open(args.out / "tuning.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([COLUMNS, *rows])
    winner = max(scores, key=scores.get)
    MODEL.parent.mkdir(exist_ok=True)
    shutil.copy2(args.out / f"{winner}.pth", MODEL)
    print("\ntuning scores", {n: round(s, 4) for n, s in scores.items()})
    print(f"final model: {winner}, saved as models/{MODEL.name}")


if __name__ == "__main__":
    main()
