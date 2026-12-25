"""Garment segmentation with classical image processing only.

Gaussian blur -> Canny edges -> closing -> hole filling -> opening -> main region.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from stylematch.region import trim_bars

WORK_SIZE = 400     # the longer side is resized to this, so one setting suits every image size
MIN_AREA = 0.05     # a mask below this share of the region is not trusted
# Chosen on 300 CCP photos by scripts/stage3_tune.py. Sizes are in pixels at WORK_SIZE.
SETTINGS = {"blur": 5, "canny": (50, 150), "closing": 7, "opening": 33}


def disk(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def segmentation_steps(region, settings=SETTINGS):
    """Every step for an RGB region, at working size: a dictionary of images in order."""
    grey = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    x1, x2 = trim_bars(grey)  # padding bars have strong straight edges: leave them out
    scale = WORK_SIZE / max(grey.shape)
    size = (max(1, round(grey.shape[1] * scale)), max(1, round(grey.shape[0] * scale)))
    small = cv2.resize(grey, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    blurred = cv2.GaussianBlur(small, (settings["blur"], settings["blur"]), 0)
    edges = cv2.Canny(blurred, *settings["canny"])
    edges[:, :round(x1 * scale)] = 0
    edges[:, round(x2 * scale):] = 0

    # The black border keeps the closing from sticking to the image border.
    pad = settings["closing"]
    padded = cv2.copyMakeBorder(edges, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, disk(settings["closing"]))[pad:-pad, pad:-pad]
    filled = binary_fill_holes(closed > 0).astype(np.uint8) * 255
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, disk(settings["opening"]))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    main = np.zeros_like(opened)
    if count > 1:  # label 0 is the background
        main[labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()] = 255
    return {"grey": small, "blur": blurred, "canny": edges, "closing": closed,
            "hole filling": filled, "opening": opened, "main region": main}


def segment(region, settings=SETTINGS):
    """Mask (True = garment), its box (x1, y1, x2, y2), and whether segmentation worked.

    If the mask is empty or unreasonably small, the whole region is returned with False.
    """
    height, width = region.shape[:2]
    small = segmentation_steps(region, settings)["main region"]
    mask = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST) > 0
    if mask.mean() < MIN_AREA:
        return np.ones((height, width), bool), (0, 0, width, height), False
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return mask, (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1), True
