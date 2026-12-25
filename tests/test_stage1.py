"""Tiny examples whose answers are known by hand. Run: python -m pytest tests"""
import numpy as np
import pytest

from stylematch.color import color_histogram, histogram_intersection
from stylematch.crop import crop_garment, widen_box
from stylematch.retrieval import cross_variant_recall_at_k, rank_gallery, recall_at_k


def test_recall_at_k_known_answer():
    gallery_ids = ["A", "B", "A", "C"]
    query_ids = ["A", "B", "C", "D"]
    similarity = [
        [0.9, 0.1, 0.8, 0.2],  # A: first correct at rank 1 (two correct, counted once)
        [0.9, 0.8, 0.1, 0.2],  # B: first correct at rank 2
        [0.9, 0.8, 0.7, 0.1],  # C: first correct at rank 4
        [0.9, 0.8, 0.7, 0.1],  # D: not in the gallery, never correct
    ]
    ranking = rank_gallery(similarity)
    assert ranking[0].tolist() == [0, 2, 3, 1]
    recall = recall_at_k(ranking, query_ids, gallery_ids, ks=(1, 2, 3, 4))
    assert recall == {1: 0.25, 2: 0.5, 3: 0.5, 4: 0.75}


def test_cross_variant_recall_known_answer():
    gallery_ids = ["A", "A", "B", "B", "C"]
    gallery_variants = ["01", "02", "01", "02", "01"]
    query_ids = ["A", "B", "C"]
    query_variants = ["01", "01", "01"]
    similarity = [
        [0.9, 0.8, 0.1, 0.2, 0.3],  # A01: A01 ignored, then A02 is first -> rank 1
        [0.7, 0.1, 0.9, 0.6, 0.2],  # B01: B01 ignored, then A01, B02 -> rank 2
        [0.1, 0.2, 0.3, 0.4, 0.9],  # C01: only its own variant exists -> not used
    ]
    recall, used = cross_variant_recall_at_k(
        similarity, query_ids, query_variants, gallery_ids, gallery_variants, ks=(1, 2))
    assert used == 2
    assert recall == {1: 0.5, 2: 1.0}
    # The standard metric counts the same-variant photos: every query is correct at rank 1.
    assert recall_at_k(rank_gallery(similarity), query_ids, gallery_ids, ks=(1,)) == {1: 1.0}


@pytest.mark.parametrize("box, expected", [
    ((50, 0, 100, 100), (50, 0, 100, 100)),     # exactly half: unchanged
    ((100, 20, 110, 120), (80, 20, 130, 120)),  # 10 wide -> 50, 20 more on each side
    ((0, 0, 10, 100), (0, 0, 50, 100)),         # left border: shifted inside
    ((246, 0, 256, 100), (206, 0, 256, 100)),   # right border: shifted inside
])
def test_widen_box(box, expected):
    assert widen_box(box, 256) == expected


def test_crop_has_the_widened_size():
    image = np.zeros((256, 256, 3), np.uint8)
    assert crop_garment(image, (100, 20, 110, 120)).shape == (100, 50, 3)


def test_color_similarity():
    red = np.full((10, 10, 3), (255, 0, 0), np.uint8)
    blue = np.full((10, 10, 3), (0, 0, 255), np.uint8)
    hists = np.array([color_histogram(red), color_histogram(blue)])
    assert np.allclose(histogram_intersection(hists, hists), np.eye(2))
