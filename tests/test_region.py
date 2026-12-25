"""The three routes of find_region, and the padding bars."""
import cv2
import numpy as np
import pytest

from stylematch import person
from stylematch.region import find_region, has_plain_background

needs_data = pytest.mark.skipif(not person.PENN.exists(), reason="needs the datasets in data/ (README.md, section 5)")


def shop_photo():
    """White 256x256 photo with a dark garment in the middle and grey bars at the sides."""
    image = np.full((256, 256, 3), 250, np.uint8)
    image[40:220, 90:170] = 60
    image[:, :42] = image[:, -42:] = 225
    return image


def busy_photo():
    """Coarse random blocks: a busy background without a person."""
    blocks = np.random.default_rng(0).integers(0, 255, (40, 30, 3), np.uint8)
    return cv2.resize(blocks, (300, 400), interpolation=cv2.INTER_NEAREST)


def test_plain_background_uses_the_full_image():
    assert has_plain_background(shop_photo())
    assert find_region(shop_photo()) == ((0, 0, 256, 256), "plain background")


def test_garment_edges_near_the_bars_are_still_seen():
    """The bars must not hide a busy background between them."""
    image = busy_photo()[:300]
    image[:, :48] = image[:, -48:] = 225
    assert not has_plain_background(image)


@needs_data
def test_street_photo_uses_the_person():
    name = "FudanPed00020"  # a train image
    box, route = find_region(person.load_photo(name))
    assert route == "person"
    assert person.iou(box, person.load_boxes(name)).max() >= 0.5


def test_busy_photo_without_person_uses_the_full_image():
    assert find_region(busy_photo()) == ((0, 0, 300, 400), "no person")
