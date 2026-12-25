"""Bag of visual words on a tiny vocabulary, and the tuning split."""
import numpy as np
import pytest

from stylematch.bovw import InvertedIndex, inverse_document_frequency, stack, tf_idf, word_counts
from stylematch.data import INSHOP, SUBSET, load_metadata, load_tuning, load_vocabulary_data
from stylematch.features import EMPTY, edge_grid, sift
from stylematch.search import combine

WORDS = np.zeros((3, 128), np.float32)
WORDS[1, 0], WORDS[2, 1] = 100, 100


def photo(*numbers):
    """Descriptors that lie on the given words."""
    return WORDS[list(numbers)].astype(np.uint8)


def test_word_counts():
    assert word_counts(photo(0, 1, 1), WORDS).toarray().tolist() == [[1, 2, 0]]


def test_rare_words_weigh_more_and_common_words_nothing():
    idf = inverse_document_frequency(stack([word_counts(photo(0, 1), WORDS), word_counts(photo(0), WORDS)]))
    assert idf[0] == 0 and idf[1] > 0


def test_index_equals_cosine_and_empty_photos_do_not_crash():
    idf = np.array([1, 2, 3], np.float32)
    rows = tf_idf(stack([word_counts(d, WORDS) for d in (photo(0, 1), photo(2, 2), EMPTY)]), idf)
    similarity = InvertedIndex(rows).search(rows)
    assert np.allclose(similarity, rows.toarray() @ rows.toarray().T)
    assert np.allclose(np.diag(similarity), [1, 1, 0])  # the empty photo is similar to nothing


def test_a_blank_crop_has_no_keypoints_and_no_edges():
    points, descriptors = sift(np.full((60, 40, 3), 128, np.uint8), 2)
    assert points.shape == (0, 4) and descriptors.shape == (0, 128)
    assert edge_grid(np.full((128, 128), 128, np.uint8)).tolist() == [0] * 64


def test_combine_is_a_weighted_sum_on_one_scale():
    parts = {"color": np.array([[2.0, 4.0]]), "hog": np.array([[10.0, 30.0]]), "edges": None, "bovw": None}
    scaling = {"color": (3, 1), "hog": (20, 10)}
    weights = {"color": 0.5, "hog": 0.5, "edges": 0, "bovw": 0}
    assert combine(parts, scaling, weights).tolist() == [[-1.0, 1.0]]


@pytest.mark.skipif(not (INSHOP.exists() and SUBSET.exists()), reason="needs the datasets in data/ (README.md, section 5)")
def test_tuning_items_are_separate():
    query, gallery = load_tuning()
    items = {r["item_id"] for r in query}
    assert items == {r["item_id"] for r in gallery} and len(items) == 400
    for split in ("train", "val_query", "val_gallery"):
        assert not items & {r["item_id"] for r in load_metadata(split)}
    load_vocabulary_data()  # asserts that it has no tuning or validation item
