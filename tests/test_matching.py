"""Ratio test and RANSAC on made-up points whose transformation is known."""
import cv2
import numpy as np

from stylematch.matching import find_transformation, match_crops, nearest_two

RNG = np.random.default_rng(0)


def test_nearest_two_equals_opencv():
    a, b = RNG.integers(0, 256, (80, 128), np.uint8), RNG.integers(0, 256, (120, 128), np.uint8)
    pairs = cv2.BFMatcher().knnMatch(a.astype(np.float32), b.astype(np.float32), k=2)
    nearest, ratio = nearest_two(a, b)
    assert nearest.tolist() == [first.trainIdx for first, _ in pairs]
    assert np.allclose(ratio, [first.distance / second.distance for first, second in pairs])


def test_ransac_finds_rotation_scale_and_shift_despite_wrong_pairs():
    a = RNG.uniform(0, 200, (40, 2)).astype(np.float32)
    angle, scale = np.deg2rad(30), 1.5
    turn = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    b = (a @ turn.T + (20, -10)).astype(np.float32)
    b[:15] = RNG.uniform(0, 300, (15, 2))  # 15 of the 40 pairs are wrong
    matrix, agree = find_transformation(a, b, 3)
    assert np.allclose(matrix, np.hstack([turn, [[20], [-10]]]), atol=0.1)
    assert agree[15:].all() and agree[:15].sum() <= 2


def test_extreme_scale_is_rejected():
    a = RNG.uniform(0, 200, (20, 2)).astype(np.float32)
    matrix, agree = find_transformation(a, a * 10, 3)
    assert matrix is None and not agree.any()


def test_too_few_points_do_not_crash():
    none, one = (np.zeros((0, 4), np.float32), np.zeros((0, 128), np.uint8)), (np.ones((1, 4), np.float32), np.ones((1, 128), np.uint8))
    many = RNG.uniform(0, 99, (30, 4)).astype(np.float32), RNG.integers(0, 256, (30, 128), np.uint8)
    for a, b in ((none, many), (many, none), (one, many), (many, one), (none, none)):
        assert match_crops(*a, *b, 0.8, 5)["inliers"] == 0
    assert match_crops(*many, *many, 0.8, 5)["inliers"] == 30
