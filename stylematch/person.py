"""Person detection: HOG + linear SVM, sliding window, trained on Penn-Fudan.

The window is 64x128 pixels. A person fills the inner part of it: there is a
margin of 10% of the window height on every side. Annotated boxes are expanded
by that margin to make training windows, and detected windows are shrunk by it
to get the person box back.
"""
import csv
import re
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PENN = ROOT / "data" / "raw" / "pennfudan"
SPLIT_FILE = ROOT / "splits" / "pennfudan_split.csv"
MODEL = ROOT / "models" / "person_hog_svm.joblib"

CELL = 8                     # HOG cell size in pixels
WIN_W, WIN_H = 64, 128       # window size in pixels
BLOCKS = (15, 7)             # 2x2-cell blocks in one window (rows, columns)
MARGIN = 0.10                # margin on every side, as a share of the window height
SCALE_STEP = 1.1             # each pyramid level is 1.1 times smaller
MIN_PERSON = 0.5             # find_person ignores boxes lower than this share of the image height
BORDER = 0.25                # image border added before the search, as a share of the image height


# ---------- Penn-Fudan data ----------

def load_split(split):
    """Image names of one split: train, val or test."""
    with open(SPLIT_FILE, newline="", encoding="utf-8") as f:
        return [row["image"] for row in csv.DictReader(f) if row["split"] == split]


def load_photo(name):
    image = cv2.imread(str(PENN / "PNGImages" / f"{name}.png"))
    if image is None:
        raise FileNotFoundError(name)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_boxes(name):
    """Annotated person boxes (x1, y1, x2, y2). The file counts pixels from 1, we count from 0."""
    text = (PENN / "Annotation" / f"{name}.txt").read_text(encoding="utf-8", errors="replace")
    found = re.findall(r"\((\d+), (\d+)\) - \((\d+), (\d+)\)", text)
    return np.array([(int(a) - 1, int(b) - 1, int(c), int(d)) for a, b, c, d in found], float).reshape(-1, 4)


def load_added(name):
    """True for each box that Penn-Fudan added later: very small or heavily occluded people."""
    with open(PENN / "added-object-list.txt", encoding="utf-8") as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    added = {int(index) for image, index in rows if image == f"{name}.png"}
    return np.array([i in added for i in range(1, len(load_boxes(name)) + 1)], bool)


# ---------- boxes ----------

def box_to_window(box):
    """Expand a person box to a 1:2 window that contains the margin."""
    x1, y1, x2, y2 = box
    height = (y2 - y1) / (1 - 2 * MARGIN)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return np.array([cx - height / 4, cy - height / 2, cx + height / 4, cy + height / 2])


def windows_to_boxes(windows):
    """Shrink windows by the margin to get person boxes."""
    windows = np.asarray(windows, float).reshape(-1, 4)
    margin = MARGIN * (windows[:, 3] - windows[:, 1])
    return windows + np.stack([margin, margin, -margin, -margin], axis=1)


def iou(box, boxes):
    """Intersection over union of one box with many."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    w = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    h = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / ((box[2] - box[0]) * (box[3] - box[1]) + area - inter)


def non_max_suppression(boxes, scores, max_iou):
    """Keep the best box, drop the boxes that overlap it too much, repeat."""
    order, keep = np.argsort(-scores), []
    while len(order):
        best, order = order[0], order[1:]
        keep.append(best)
        order = order[iou(boxes[best], boxes[order]) <= max_iou]
    return np.array(keep, int)


def match(boxes, scores, truth, min_iou=0.5):
    """Best detection first: each takes the free annotated person it overlaps most.

    Returns, for each detection, the index of its person or -1 (false detection).
    """
    result, free = np.full(len(boxes), -1), np.ones(len(truth), bool)
    for d in np.argsort(-scores):
        overlap = np.where(free, iou(boxes[d], truth), 0)
        if len(truth) and overlap.max() >= min_iou:
            result[d] = overlap.argmax()
            free[result[d]] = False
    return result


# ---------- HOG ----------

def hog_blocks(grey):
    """HOG of a whole grey image: 36 numbers per block of 2x2 cells.

    Same result as skimage.feature.hog (tested), but much faster on whole images.
    """
    # 1. Edge strength and direction (0 to 180 degrees) at every pixel.
    grey = grey.astype(np.float32)
    dx, dy = np.zeros_like(grey), np.zeros_like(grey)
    dx[:, 1:-1] = grey[:, 2:] - grey[:, :-2]
    dy[1:-1] = grey[2:] - grey[:-2]
    strength = np.hypot(dx, dy)
    direction = (np.rad2deg(np.arctan2(dy, dx)) % 180 // 20).astype(int) % 9  # 9 bins of 20 degrees

    # 2. For every 8x8 cell, the mean edge strength in each direction.
    rows, cols = grey.shape[0] // CELL, grey.shape[1] // CELL
    cells = np.zeros((rows, cols, 9), np.float32)
    for d in range(9):
        part = (strength * (direction == d))[:rows * CELL, :cols * CELL]
        cells[:, :, d] = part.reshape(rows, CELL, cols, CELL).mean(axis=(1, 3))

    # 3. Join 2x2 cells into blocks and normalise each block (L2, clip at 0.2, L2 again).
    blocks = np.concatenate([cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]], axis=2)
    for limit in (0.2, None):
        blocks = blocks / np.sqrt((blocks ** 2).sum(axis=2, keepdims=True) + 1e-10)
        if limit:
            blocks = np.minimum(blocks, limit)
    return blocks


def window_vector(image, window):
    """HOG vector of one window, used for training samples.

    The window is cut with one extra cell on every side, and the outer blocks are
    dropped. So edges at the window border are the same as in a whole-image search.
    """
    x1, y1, x2, y2 = window
    cell = (y2 - y1) * CELL / WIN_H
    x1, y1, x2, y2 = (int(round(v)) for v in (x1 - cell, y1 - cell, x2 + cell, y2 + cell))
    pad = max(0, -x1, -y1, x2 - image.shape[1], y2 - image.shape[0])
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = cv2.cvtColor(image[y1 + pad:y2 + pad, x1 + pad:x2 + pad], cv2.COLOR_RGB2GRAY)
    size = (WIN_W + 2 * CELL, WIN_H + 2 * CELL)
    shrink = crop.shape[0] > size[1]
    grey = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return hog_blocks(grey)[1:-1, 1:-1].ravel()


# ---------- detector ----------

def sliding_windows(image, svm, min_score, with_vectors=False):
    """Score every window position at every scale; keep those above min_score.

    Returns windows (x1, y1, x2, y2) in image coordinates, scores, and HOG vectors if asked.
    """
    border = int(BORDER * image.shape[0])  # so a person who fills the image still fits a window
    grey = cv2.copyMakeBorder(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
                              border, border, border, border, cv2.BORDER_REPLICATE)
    rows, cols = BLOCKS
    weights = svm.coef_[0].astype(np.float32).reshape(rows, cols, 36)
    windows, scores, vectors = [], [], []
    scale = 1.0
    while min(grey.shape[0] / scale / WIN_H, grey.shape[1] / scale / WIN_W) >= 1:
        size = (int(grey.shape[1] / scale), int(grey.shape[0] / scale))
        blocks = hog_blocks(cv2.resize(grey, size, interpolation=cv2.INTER_AREA))
        # Every group of 15x7 neighbouring blocks is one window, 8 pixels apart.
        # The SVM score is a weighted sum, so add it up block by block for all windows at once.
        down, across = blocks.shape[0] - rows + 1, blocks.shape[1] - cols + 1
        score = np.full((down, across), svm.intercept_[0], np.float32)
        for r in range(rows):
            for c in range(cols):
                score += blocks[r:r + down, c:c + across] @ weights[r, c]
        for r, c in zip(*np.nonzero(score > min_score)):
            x, y = c * CELL * scale - border, r * CELL * scale - border
            center_x, center_y = x + WIN_W * scale / 2, y + WIN_H * scale / 2
            if not (0 < center_x < image.shape[1] and 0 < center_y < image.shape[0]):
                continue  # the window lies mostly in the added border
            windows.append((x, y, x + WIN_W * scale, y + WIN_H * scale))
            scores.append(score[r, c])
            if with_vectors:
                vectors.append(blocks[r:r + rows, c:c + cols].ravel())
        scale *= SCALE_STEP
    windows, scores = np.array(windows).reshape(-1, 4), np.array(scores)
    return (windows, scores, vectors) if with_vectors else (windows, scores)


def detect_people(image, svm, min_score, max_iou):
    """Person boxes and scores, best first. Boxes are clipped to the image."""
    windows, scores = sliding_windows(image, svm, min_score)
    boxes = windows_to_boxes(windows)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image.shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image.shape[0])
    keep = non_max_suppression(boxes, scores, max_iou)
    return boxes[keep], scores[keep]


@lru_cache(maxsize=1)
def load_detector():
    return joblib.load(MODEL)


def largest_box(boxes, image_height, min_share):
    """The tallest box, or None if there is none or it is too small to be the main person."""
    if not len(boxes):
        return None
    heights = boxes[:, 3] - boxes[:, 1]
    best = heights.argmax()
    return boxes[best] if heights[best] >= min_share * image_height else None


def find_person(image):
    """The box (x1, y1, x2, y2) of the main person in an RGB image, or None.

    The main person is the largest detection: the most certain one is often a
    passer-by. With None, the app continues with the full image.
    """
    saved = load_detector()
    boxes, _ = detect_people(image, saved["svm"], saved["min_score"], saved["max_iou"])
    box = largest_box(boxes, image.shape[0], MIN_PERSON)
    return None if box is None else tuple(int(round(v)) for v in box)
