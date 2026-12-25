"""The one crop function of the project. Both approaches must use it."""


def widen_box(box, image_width):
    """Widen a box that is narrower than half its height to half its height.

    The box grows equally on both sides. If that would cross the image border,
    the widened box is shifted back inside, so it keeps its full width.
    Other boxes are returned unchanged. The top and bottom never change.
    """
    x1, y1, x2, y2 = box
    height = y2 - y1
    if 2 * (x2 - x1) >= height:
        return box

    new_width = min((height + 1) // 2, image_width)  # half the height, rounded up
    new_x1 = (x1 + x2 - new_width) // 2              # same centre as before
    new_x1 = max(0, min(new_x1, image_width - new_width))
    return new_x1, y1, new_x1 + new_width, y2


def crop_garment(image, box):
    """Cut the garment out of an image array, correcting very thin boxes."""
    x1, y1, x2, y2 = widen_box(box, image.shape[1])
    return image[y1:y2, x1:x2]
