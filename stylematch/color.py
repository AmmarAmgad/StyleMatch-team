"""Colour histogram: how much of each colour a crop contains."""
import cv2
import numpy as np

BINS = (16, 4, 4)  # hue, saturation, value


def color_histogram(crop, mask=None):
    """HSV histogram of an RGB crop as a vector of 256 numbers that sum to 1.

    With a mask (True = garment), only those pixels are counted.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None if mask is None else mask.astype(np.uint8), BINS, [0, 180, 0, 256, 0, 256])
    return hist.flatten() / hist.sum()


def histogram_intersection(queries, gallery):
    """Similarity matrix: shared colour mass, from 0 (nothing) to 1 (identical)."""
    return np.array([np.minimum(q, gallery).sum(axis=1) for q in queries])
