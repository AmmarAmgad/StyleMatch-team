"""Small checks of the detector parts with answers known by hand."""
import numpy as np
import pytest
from skimage.feature import hog
from sklearn.svm import LinearSVC

from stylematch import person


def test_window_and_box_are_inverse():
    box = np.array([10, 20, 40, 100])  # 30x80 -> window 50x100, margin 10
    window = person.box_to_window(box)
    assert np.allclose(window, [0, 10, 50, 110])
    assert np.allclose(person.windows_to_boxes([window]), [box])


def test_iou():
    assert np.allclose(person.iou([0, 0, 10, 10], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]), [1, 1 / 3, 0])


def test_non_max_suppression():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], float)
    assert person.non_max_suppression(boxes, np.array([0.5, 0.9, 0.1]), 0.5).tolist() == [1, 2]


def test_each_person_is_matched_once():
    truth = np.array([[0, 0, 10, 10]], float)
    boxes = np.array([[0, 0, 10, 9], [0, 0, 10, 10]], float)
    assert person.match(boxes, np.array([0.9, 0.8]), truth).tolist() == [0, -1]


def test_hog_equals_skimage():
    rng = np.random.default_rng(0)
    smooth = np.kron(rng.integers(0, 255, (9, 7)), np.ones((16, 16))).astype(np.uint8)  # flat areas too
    for grey in (rng.integers(0, 255, (144, 85), np.uint8), smooth):
        expected = hog(grey, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                       block_norm="L2-Hys", feature_vector=False)
        ours = person.hog_blocks(grey)
        assert np.allclose(ours, expected.reshape(ours.shape), atol=1e-3)


def test_search_gives_the_same_hog_as_a_training_window():
    """A window found by the search and the same window cut out must have equal features."""
    image = np.random.default_rng(0).integers(0, 255, (256, 200, 3), np.uint8)
    svm = LinearSVC()
    svm.coef_, svm.intercept_ = np.random.default_rng(1).normal(size=(1, 15 * 7 * 36)), np.array([1.0])
    windows, scores, vectors = person.sliding_windows(image, svm, -np.inf, with_vectors=True)
    assert np.allclose(scores, svm.decision_function(vectors), atol=1e-3)
    i = next(i for i, w in enumerate(windows) if w[3] - w[1] == 128 and w[0] >= 8 and w[1] >= 8)
    assert np.allclose(vectors[i], person.window_vector(image, windows[i]), atol=1e-5)


def test_largest_box():
    boxes = np.array([[0, 0, 10, 20], [0, 0, 40, 80], [0, 0, 15, 30]], float)
    assert person.largest_box(boxes, 100, 0.5).tolist() == [0, 0, 40, 80]
    assert person.largest_box(boxes, 200, 0.5) is None  # 80 is less than half of 200
    assert person.largest_box(np.zeros((0, 4)), 100, 0) is None


def test_every_detection_overlaps_the_image():
    image = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    svm = LinearSVC()
    svm.coef_, svm.intercept_ = np.zeros((1, 15 * 7 * 36)), np.array([1.0])  # accepts every window
    boxes, _ = person.detect_people(image, svm, 0, 0.3)
    assert len(boxes) and (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()


@pytest.mark.skipif(not (person.MODEL.exists() and person.PENN.exists()), reason="needs the datasets in data/ (README.md, section 5)")
def test_find_person_both_cases():
    """A photo with one large person gives a box on that person; an empty wall gives None."""
    name = "FudanPed00020"
    assert name not in person.load_split("test")
    box = person.find_person(person.load_photo(name))
    assert box is not None
    assert person.iou(box, person.load_boxes(name)).max() >= 0.5
    assert person.find_person(np.full((400, 300, 3), 200, np.uint8)) is None
