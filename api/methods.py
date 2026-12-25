"""The search methods of the API.

A method gets an RGB image (height, width, 3), a box (x1, y1, x2, y2) in pixels or None,
and the number of items k. It returns the same dictionary as stylematch.pipeline.search:
box, route, garment_type, results (item_id, category, photo, score, inliers).
`inliers` may be None for a method without RANSAC.
"""
import logging
from importlib.util import find_spec

from stylematch import pipeline

CATALOGUE = "demo_catalogue"


def classical(image, box, k):
    return pipeline.search(image, box, k, catalogue=CATALOGUE)


def resnet(image, box, k):
    from stylematch import cnn  # imported late: the classical search also works without PyTorch
    return cnn.search(image, box, k)


METHODS = {
    "classical": classical,
    "resnet": None,  # switched on by start_resnet() when everything it needs is there
}


def start_resnet():
    """Load the ResNet at server start. If something is missing, only the classical search is offered."""
    root = pipeline.ROOT
    needed = [root / "models" / "resnet18_finetuned.pth", root / "data" / "features" / "demo_catalogue_resnet.joblib"]
    missing = [f.name for f in needed if not f.exists()] + [m for m in ("torch", "torchvision") if not find_spec(m)]
    if missing:
        logging.warning("ResNet search is off. Missing: %s (README.md, section 15)", ", ".join(missing))
        return
    try:
        from stylematch import cnn
        cnn.load_catalogue()  # also loads the network and checks that the two belong together
        METHODS["resnet"] = resnet
    except Exception:
        logging.exception("ResNet search is off because it could not be loaded")


def match_strength(inliers):
    """A word for the evidence from RANSAC. The limits come from stage 5A on validation:
    15 or more inliers were correct in 90% of the cases, 8 to 14 in 58%, 4 to 7 in 16%.

    "none" does not mean wrong: 74% of the correct photos had no inliers.
    "strong" does not mean right: on the demo catalogue 12 of 19 were correct (stage5b_match_strength.py).
    """
    if not inliers:
        return "none"
    return "strong" if inliers >= 15 else "medium" if inliers >= 8 else "weak"
