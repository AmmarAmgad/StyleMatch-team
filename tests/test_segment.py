"""Segmentation on drawings whose answer is known."""
import numpy as np

from stylematch.ccp import iou_and_dice
from stylematch.segment import segment


def test_a_dark_garment_on_a_plain_background_is_found():
    image = np.full((400, 300, 3), 240, np.uint8)
    truth = np.zeros((400, 300), bool)
    truth[100:300, 80:220] = True
    image[truth] = 50
    mask, box, worked = segment(image)
    assert worked
    assert iou_and_dice(mask, truth)[0] > 0.9
    assert np.abs(np.array(box) - (80, 100, 220, 300)).max() <= 5


def test_an_empty_photo_returns_the_whole_region():
    mask, box, worked = segment(np.full((100, 60, 3), 200, np.uint8))
    assert not worked and mask.all() and box == (0, 0, 60, 100)


def test_iou_and_dice_known_answer():
    a, b = np.zeros((2, 4), bool), np.zeros((2, 4), bool)
    a[0], b[:, :2] = True, True  # 4 pixels each, 2 shared
    assert np.allclose(iou_and_dice(a, b), (2 / 6, 4 / 8))
