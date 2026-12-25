"""Decide which part of a photo to analyse, before segmentation.

Shop and flat-lay photos have a plain background: use the full image.
Street photos do not: look for a person first, and use the full image if none is found.
"""
import cv2
import numpy as np

from stylematch.person import find_person

HEIGHT = 256        # the longer side of the image is resized to this, so edges are comparable
MAX_BAR = 0.18      # padding bars are at most this share of the width, on each side
STRIP = 0.05        # width of the measured strip on each side, as a share of the width
EDGE = 8            # a pixel is "busy" if the grey level changes by more than this per pixel
PLAIN_LIMIT = 0.27  # chosen by scripts/stage3_route.py on training images


def trim_bars(grey):
    """Left and right columns (x1, x2) of the image without uniform side bars.

    A bar column has almost the same grey level from top to bottom as the outermost
    column. Three more pixels are removed so the edge of the bar disappears too.
    """
    width = grey.shape[1]
    cut = []
    for side in (grey, grey[:, ::-1]):
        level = np.median(side[:, 0])
        n = 0
        while n < int(MAX_BAR * width) and np.abs(side[:, n].astype(float) - level).max() < 8:
            n += 1
        cut.append(n + 3 if n else 0)
    return cut[0], width - cut[1]


def border_busyness(image):
    """Share of pixels with a noticeable edge in the strips at the left and right border."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    scale = HEIGHT / max(grey.shape)
    grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x1, x2 = trim_bars(grey)
    grey = grey[:, x1:x2].astype(np.float32)
    dx, dy = cv2.Sobel(grey, cv2.CV_32F, 1, 0) / 4, cv2.Sobel(grey, cv2.CV_32F, 0, 1) / 4
    busy = np.hypot(dx, dy) > EDGE
    strip = max(1, int(STRIP * grey.shape[1]))
    return float(np.hstack([busy[:, :strip], busy[:, -strip:]]).mean())


def has_plain_background(image):
    return border_busyness(image) <= PLAIN_LIMIT


def find_region(image):
    """The box (x1, y1, x2, y2) to analyse in an RGB image, and the route taken.

    Routes: "plain background" (full image), "person" (person box), "no person" (full image).
    """
    full = (0, 0, image.shape[1], image.shape[0])
    if has_plain_background(image):
        return full, "plain background"
    person_box = find_person(image)
    if person_box is None:
        return full, "no person"
    return person_box, "person"
