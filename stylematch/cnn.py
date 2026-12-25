"""The CNN approach: a torchvision ResNet turns a garment crop into 512 numbers (an embedding).

Two photos are compared with the cosine similarity of their embeddings. The network is trained
to classify the training items; for the search the classifier is thrown away (Member 6).
"""
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from stylematch.crop import crop_garment

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "resnet18_finetuned.pth"
CATALOGUE = ROOT / "data" / "features" / "demo_catalogue_resnet.joblib"
SIDE = 224                    # the input size ResNet was pretrained with
MEAN = (0.485, 0.456, 0.406)  # mean and spread of the ImageNet colours, also from the pretraining
STD = (0.229, 0.224, 0.225)


def square(crop):
    """An RGB crop as a 224x224 image. White on the short sides keeps the garment's proportions."""
    height, width = crop.shape[:2]
    scale = SIDE / max(height, width)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    crop = cv2.resize(crop, (new_width, new_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    top, left = (SIDE - new_height) // 2, (SIDE - new_width) // 2
    return cv2.copyMakeBorder(crop, top, SIDE - new_height - top, left, SIDE - new_width - left,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def to_input(images):
    """A batch of 224x224 RGB images (N, 224, 224, 3), 0 to 255, as the network's input."""
    x = images.permute(0, 3, 1, 2).float() / 255
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - mean) / std


class GarmentNet(nn.Module):
    """ResNet-18 without its last layer. The output is an embedding of length 1."""

    def __init__(self, pretrained):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.size = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Identity()          # the ImageNet classifier (1000 classes) is not needed

    def forward(self, x):
        return F.normalize(self.backbone(x))  # with length 1, a dot product is the cosine similarity


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def embed(net, crops, batch=64):
    """Embeddings of RGB crops (any sizes), one row per crop. `crops` may be a generator."""
    net.eval()
    where, rows, waiting = next(net.parameters()).device, [], []

    def flush():
        with torch.inference_mode():
            rows.append(net(to_input(torch.from_numpy(np.stack(waiting)).to(where))).float().cpu().numpy())
        waiting.clear()

    for crop in crops:
        waiting.append(square(crop))
        if len(waiting) == batch:
            flush()
    if waiting:
        flush()
    return np.concatenate(rows)


@lru_cache(maxsize=1)
def load_finetuned():
    """The fine-tuned network and its identity number (a new one for every training)."""
    saved = torch.load(MODEL, map_location="cpu", weights_only=True)
    net = GarmentNet(pretrained=False)
    net.load_state_dict(saved["network"])
    return net.to(device()).eval(), saved["model_id"]


@lru_cache(maxsize=1)
def load_catalogue():
    """Records and embeddings of the demo catalogue, made by scripts/stage6_catalogue.py."""
    saved = joblib.load(CATALOGUE)
    if saved["model_id"] != load_finetuned()[1]:
        raise RuntimeError("The ResNet catalogue was made with another model. Run scripts/stage6_catalogue.py again.")
    return saved


def search(image, box=None, k=10):
    """Search the demo catalogue. Same input and output as stylematch.pipeline.search.

    The box, the crop and the size limit are the same as in the classical system, so the
    two methods differ only in how they describe the crop.
    """
    from stylematch import pipeline  # here, so that training does not need the classical system

    settings = pipeline.load_settings()
    if box is None:
        box, route = pipeline.automatic_box(image, settings["automatic_crop"])
    else:
        box, route = pipeline.clean_box(box, image), "manual box"
    crop = pipeline.fit_query(crop_garment(image, box), settings["query_limit"], settings["query_side"])
    catalogue = load_catalogue()
    scores = catalogue["embeddings"] @ embed(load_finetuned()[0], [crop])[0]

    results, seen = [], set()
    for g in np.argsort(-scores, kind="stable"):
        record = catalogue["records"][g]
        if record["item_id"] in seen:  # each item once, with its best photo
            continue
        seen.add(record["item_id"])
        results.append({"item_id": record["item_id"], "category": record["category"], "photo": record["path"],
                        "score": round(float(scores[g]), 4), "inliers": None})
        if len(results) == k:
            break
    return {"box": tuple(int(v) for v in box), "route": route,
            "garment_type": pipeline.garment_type(crop), "results": results}
