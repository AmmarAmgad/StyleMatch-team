"""Garment-type classification: class names and HOG features."""
import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog

from stylematch.crop import crop_garment
from stylematch.data import load_full_training, load_image, load_metadata

IMAGE_SIZE = 128  # every crop is resized to 128x128 pixels
JOBS = 8          # images processed in parallel

# Near-duplicate categories are merged. Gender is ignored.
MERGE = {
    "Tees_Tanks": "Tees", "Graphic_Tees": "Tees",
    "Blouses_Shirts": "Shirts", "Shirts_Polos": "Shirts",
    "Jackets_Coats": "Jackets", "Jackets_Vests": "Jackets",
    "Denim": "Pants",  # denim is a material; the TRAIN Denim items are all trousers
}
EXCLUDED = {"Suiting"}  # too few items

BODY_PART = {
    "Tees": "upper", "Shirts": "upper", "Sweaters": "upper", "Sweatshirts_Hoodies": "upper",
    "Cardigans": "upper", "Jackets": "upper",
    "Pants": "lower", "Shorts": "lower", "Skirts": "lower", "Leggings": "lower",
    "Dresses": "full", "Rompers_Jumpsuits": "full",
}


def load_labelled(splits):
    """Subset records of the given splits, with a "label"."""
    return add_labels([r for split in splits for r in load_metadata(split)])


def load_full_labelled():
    """The full development-training set, with a "label"."""
    return add_labels(load_full_training())


def add_labels(records):
    """Add the class name to every record; excluded categories are removed."""
    records = [r for r in records if r["category"] not in EXCLUDED]
    for r in records:
        r["label"] = MERGE.get(r["category"], r["category"])
    return records


def pad_to_square(grey):
    """Add white on the short sides, so resizing keeps the garment's proportions."""
    height, width = grey.shape
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    return cv2.copyMakeBorder(grey, top, side - height - top, left, side - width - left,
                              cv2.BORDER_CONSTANT, value=255)


def prepare(record, pad):
    """Garment crop of a record as a grey image of the fixed size."""
    return prepare_crop(crop_garment(load_image(record), record["box"]), pad)


def prepare_crop(crop, pad):
    """A crop as a grey image of the fixed size, stretched or padded to a square."""
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if pad:
        grey = pad_to_square(grey)
    return cv2.resize(grey, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def hog_vector(grey, cell, visualize=False):
    """HOG: 9 edge directions per cell, normalised over blocks of 2x2 cells."""
    return hog(grey, orientations=9, pixels_per_cell=(cell, cell), cells_per_block=(2, 2),
               block_norm="L2-Hys", visualize=visualize)


def record_vector(record, cell, pad):
    return hog_vector(prepare(record, pad), cell)


def hog_features(records, cell, pad):
    """One HOG vector per record, as a matrix (images, features)."""
    vectors = Parallel(n_jobs=JOBS)(delayed(record_vector)(r, cell, pad) for r in records)
    return np.array(vectors, dtype=np.float32)
