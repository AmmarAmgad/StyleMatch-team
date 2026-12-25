"""Re-ranking on a tiny example, and the whole search() on real training photos."""
import numpy as np
import pytest

from stylematch import pipeline
from stylematch.data import SUBSET, load_image, load_metadata
from stylematch.search import make_shortlist, rerank

needs_files = pytest.mark.skipif(not (SUBSET.exists() and (pipeline.STORE / "val_gallery.joblib").exists()),
                                 reason="needs data/ and the features of scripts/stage4_evaluate.py (README.md, section 18)")


def test_rerank_moves_verified_photos_up_but_only_inside_the_shortlist():
    scores = np.array([3.0, 2.9, 1.0, 0.5])
    shortlist = make_shortlist(scores, None, 2, False)
    assert shortlist.tolist() == [0, 1]
    assert np.argsort(-rerank(scores, shortlist, np.array([0, 20]), 0.1)).tolist() == [1, 0, 2, 3]
    assert np.argsort(-rerank(scores, shortlist, np.array([0, 20]), 0)).tolist() == [0, 1, 2, 3]  # weight 0 = no RANSAC


def test_joined_shortlist_has_no_photo_twice():
    joined = make_shortlist(np.array([5, 4, 3, 2, 1.0]), np.array([5, 1, 2, 3, 4.0]), 4, True)
    assert joined.tolist() == [0, 1, 4]


@pytest.fixture(scope="module")
def photo():
    record = load_metadata("val_gallery")[0]
    return record, load_image(record)


@needs_files
def test_a_catalogue_photo_finds_itself(photo):
    record, image = photo
    found = pipeline.search(image, record["box"], k=5)
    best = found["results"][0]
    assert found["route"] == "manual box"
    assert best["photo"] == record["path"] and best["item_id"] == record["item_id"] and best["inliers"] > 20
    assert set(best) == {"item_id", "category", "photo", "score", "inliers"}


@needs_files
def test_every_item_appears_once_and_in_order(photo):
    results = pipeline.search(photo[1], k=20)["results"]
    items, scores = [r["item_id"] for r in results], [r["score"] for r in results]
    assert len(items) == len(set(items)) == 20
    verified = [s for s, r in zip(scores, results) if r["inliers"] is not None]
    assert verified == sorted(verified, reverse=True)


@needs_files
def test_without_a_box_the_route_is_reported(photo):
    found = pipeline.search(photo[1])
    assert found["route"] in ("plain background", "person", "no person")
    x1, y1, x2, y2 = found["box"]
    assert 0 <= x1 < x2 <= 256 and 0 <= y1 < y2 <= 256
    assert isinstance(found["garment_type"], str)


@needs_files
def test_a_photo_without_keypoints_does_not_crash():
    found = pipeline.search(np.full((200, 150, 3), 230, np.uint8), k=3)
    assert len(found["results"]) == 3 and all(not r["inliers"] for r in found["results"])


@needs_files
def test_a_box_outside_the_image_is_an_error(photo):
    with pytest.raises(ValueError):
        pipeline.search(photo[1], (300, 300, 400, 400))
