"""Features of one garment crop: SIFT, HOG, edges and colour.

Every feature is computed inside the shared crop of the annotated box.
"""
import cv2
import numpy as np

from stylematch.color import color_histogram
from stylematch.crop import crop_garment
from stylematch.data import load_image
from stylematch.garment_type import hog_vector, prepare_crop
from stylematch.segment import segment

HOG_CELL = 16    # as in the garment-type classifier
EDGE_GRID = 8    # the crop is divided into 8x8 squares
EMPTY = np.zeros((0, 128), np.uint8)


def sift(crop, enlarge):
    """SIFT keypoints (x, y, size, angle) in crop pixels and their descriptors (n, 128)."""
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if enlarge != 1:
        grey = cv2.resize(grey, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    points, descriptors = cv2.SIFT_create().detectAndCompute(grey, None)
    if descriptors is None:  # a crop without any keypoint
        return np.zeros((0, 4), np.float32), EMPTY
    points = np.array([(p.pt[0] / enlarge, p.pt[1] / enlarge, p.size / enlarge, p.angle) for p in points], np.float32)
    return points, descriptors.astype(np.uint8)  # SIFT values are whole numbers from 0 to 255


def edge_grid(grey):
    """Share of Canny edge pixels in each square of a grid: where the crop has many edges."""
    edges = cv2.Canny(cv2.GaussianBlur(grey, (5, 5), 0), 50, 150) > 0
    side = grey.shape[0] // EDGE_GRID
    return edges.reshape(EDGE_GRID, side, EDGE_GRID, side).mean(axis=(1, 3)).ravel()


def unit(vector):
    """Scale to length 1, so a dot product is the cosine similarity. A zero vector stays zero."""
    length = np.linalg.norm(vector)
    return vector / length if length else vector


def crop_features(crop):
    """HOG, edges and colour of one crop."""
    grey = prepare_crop(crop, pad=True)  # 128x128, padded to keep the proportions
    return {
        "hog": unit(hog_vector(grey, HOG_CELL)).astype(np.float32),
        "edges": unit(edge_grid(grey)).astype(np.float32),
        "color": color_histogram(crop).astype(np.float32),
    }


def simple_features(record):
    """The features of one record, and its colour inside our segmentation mask."""
    crop = crop_garment(load_image(record), record["box"])
    masked = color_histogram(crop, segment(crop)[0]).astype(np.float32)
    return {**crop_features(crop), "color_masked": masked}


def sift_features(record, enlarge):
    return sift(crop_garment(load_image(record), record["box"]), enlarge)
