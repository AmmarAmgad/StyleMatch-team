"""The whole classical pipeline: photo -> region -> crop -> features -> search -> RANSAC -> ranked items."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import delayed

from stylematch.bovw import InvertedIndex, stack, tf_idf, word_counts
from stylematch.crop import crop_garment
from stylematch.features import crop_features, sift
from stylematch.garment_type import hog_vector, prepare_crop
from stylematch.matching import match_crops
from stylematch.region import find_region
from stylematch.search import combine, make_shortlist, rerank, similarities
from stylematch.segment import segment

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "stage4_search.joblib"
SETTINGS = ROOT / "models" / "stage5_settings.json"
STORE = ROOT / "data" / "features"
GARMENT_MODEL = ROOT / "models" / "garment_type_hog_svm.joblib"
CATALOGUE = "val_gallery"  # the photos that search() looks through, a file in data/features
REGION_SIDE = 800  # larger photos are shrunk to this before looking for the region (street photos in CCP have this size)


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL)


def load_settings():
    return json.loads(SETTINGS.read_text())


def save_settings(**new):
    settings = load_settings() if SETTINGS.exists() else {}
    SETTINGS.write_text(json.dumps({**settings, **new}, indent=2))


def resize_longer_side(image, side):
    """Resize an image so that its longer side has `side` pixels. The proportions stay."""
    scale = side / max(image.shape[:2])
    size = tuple(max(1, round(n * scale)) for n in (image.shape[1], image.shape[0]))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def fit_query(crop, limit, side):
    """Bring a query crop to the size of the catalogue crops: one longer than `limit` is resized to `side`.

    A phone photo has thousands of pixels: SIFT would be slow and find details that the
    small catalogue photos do not have. Crops that already have catalogue size stay as they are.
    """
    return resize_longer_side(crop, side) if max(crop.shape[:2]) > limit else crop


def describe(crop):
    """All features of one RGB crop."""
    model = load_model()
    points, descriptors = sift(crop, model["enlarge"])
    words = tf_idf(word_counts(descriptors, model["words"]), model["idf"])
    return {**crop_features(crop), "bovw": words, "keypoints": points, "descriptors": descriptors}


def gather(described):
    """Many described crops as one dictionary of matrices, like the stored features."""
    data = {f: np.array([d[f] for d in described]) for f in ("color", "hog", "edges")}
    data["bovw"] = stack([d["bovw"] for d in described])
    data["keypoints"], data["descriptors"] = ([d[f] for d in described] for f in ("keypoints", "descriptors"))
    return data


def count_inliers(points, descriptors, gallery, shortlist, ratio, threshold):
    """Verified inliers between one query and every photo of its shortlist."""
    return np.array([match_crops(points, descriptors, gallery["keypoints"][g], gallery["descriptors"][g],
                                 ratio, threshold)["inliers"] for g in shortlist])


@lru_cache(maxsize=2)
def load_gallery(name):
    return joblib.load(STORE / f"{name}.joblib")


def count_in_worker(points, descriptors, gallery_name, shortlist, ratio, threshold):
    cv2.setNumThreads(1)  # the workers already use all cores
    return count_inliers(points, descriptors, load_gallery(gallery_name), shortlist, ratio, threshold)


def count_inliers_many(pool, q, gallery_name, shortlists, settings):
    """count_inliers for many queries at once. Every worker loads the gallery itself."""
    return pool(delayed(count_in_worker)(p, d, gallery_name, s, settings["ratio"], settings["threshold"])
                for p, d, s in zip(q["keypoints"], q["descriptors"], shortlists))


def automatic_box(image, method):
    """The crop to search with when the user gives no box, and the route of find_region.

    Methods: "segmentation" (box of our mask), "full region", or "rectangle 0.5x0.7"
    (a centred rectangle with these shares of the region's width and height).
    """
    scale = max(1, max(image.shape[:2]) / REGION_SIDE)
    if scale > 1:  # find the box in a smaller copy, then scale it back
        box, route = automatic_box(resize_longer_side(image, REGION_SIDE), method)
        return clean_box([v * scale for v in box], image), route
    (x1, y1, x2, y2), route = find_region(image)
    if method == "segmentation":
        a, b, c, d = segment(image[y1:y2, x1:x2])[1]
        return (x1 + a, y1 + b, x1 + c, y1 + d), route
    if method.startswith("rectangle"):
        width, height = (float(v) for v in method.split()[1].split("x"))
        dx, dy = (x2 - x1) * (1 - width) / 2, (y2 - y1) * (1 - height) / 2
        return (round(x1 + dx), round(y1 + dy), round(x2 - dx), round(y2 - dy)), route
    return (x1, y1, x2, y2), route


@lru_cache(maxsize=2)
def load_catalogue(name=CATALOGUE):
    gallery = load_gallery(name)
    return gallery, InvertedIndex(gallery["bovw"])


@lru_cache(maxsize=1)
def load_garment_model():
    return joblib.load(GARMENT_MODEL)


def garment_type(crop):
    saved = load_garment_model()
    grey = prepare_crop(crop, saved["pad"])
    return str(saved["model"].predict([hog_vector(grey, saved["cell"])])[0])


def clean_box(box, image):
    """A user's box, rounded and cut to the image."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        raise ValueError(f"the box {box} is empty or smaller than 8 pixels inside the image")
    return x1, y1, x2, y2


def rank_photos(crop, catalogue=CATALOGUE):
    """All catalogue photos for one query crop, best first, their scores, and the inliers of the shortlist."""
    model, settings = load_model(), load_settings()
    gallery, index = load_catalogue(catalogue)
    query = describe(crop)
    parts = similarities(gather([query]), gallery, index)
    scores = combine(parts, model["scaling"], model["weights"])[0]
    shortlist = make_shortlist(scores, parts["bovw"][0], settings["shortlist"], settings["join"])
    inliers = count_inliers(query["keypoints"], query["descriptors"], gallery, shortlist, settings["ratio"], settings["threshold"])
    order = np.argsort(-rerank(scores, shortlist, inliers, settings["weight"]), kind="stable")
    scores[shortlist] += settings["weight"] * np.log1p(inliers)
    return order.tolist(), scores, dict(zip(shortlist.tolist(), inliers.tolist()))


def search(image, box=None, k=10, catalogue=CATALOGUE):
    """Search the catalogue with an RGB photo. With a box, that crop is used (manual correction).

    Returns the box and route used, the predicted garment type (information only, it
    filters nothing), and the k best items. Each item appears once, with its best photo.
    `inliers` is None for photos that were not in the shortlist, so not verified.
    """
    settings = load_settings()
    if box is None:
        box, route = automatic_box(image, settings["automatic_crop"])
    else:
        box, route = clean_box(box, image), "manual box"
    crop = fit_query(crop_garment(image, box), settings["query_limit"], settings["query_side"])
    order, scores, verified = rank_photos(crop, catalogue)

    records = load_catalogue(catalogue)[0]["records"]
    results, seen = [], set()
    for g in order:
        record = records[g]
        if record["item_id"] in seen:
            continue
        seen.add(record["item_id"])
        results.append({"item_id": record["item_id"], "category": record["category"], "photo": record["path"],
                        "score": round(float(scores[g]), 4), "inliers": verified.get(g)})
        if len(results) == k:
            break
    return {"box": tuple(int(v) for v in box), "route": route, "garment_type": garment_type(crop), "results": results}
