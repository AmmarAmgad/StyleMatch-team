"""The CNN part, with a network that has not been trained: shapes, crops file and the search itself."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from stylematch import cnn
from stylematch.crops import Crops, write_crops


def picture(seed, height=120, width=60):
    """A smooth coloured pattern: random noise would not survive JPEG."""
    import cv2
    small = np.random.default_rng(seed).integers(0, 255, (6, 4, 3), np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return cnn.GarmentNet(pretrained=False).eval()


def test_square_keeps_the_proportions():
    image = cnn.square(np.zeros((200, 100, 3), np.uint8))
    assert image.shape == (224, 224, 3)
    black = (image == 0).all(axis=2)
    assert black.any(axis=1).sum() == 224 and black.any(axis=0).sum() == 112  # white left and right


def test_embeddings_have_length_one_and_do_not_depend_on_the_batch(net):
    crops = [picture(i, 80 + 20 * i) for i in range(5)]
    together, alone = cnn.embed(net, crops, batch=2), cnn.embed(net, crops, batch=1)
    assert together.shape == (5, 512)
    assert np.allclose(np.linalg.norm(together, axis=1), 1, atol=1e-5)
    assert np.allclose(together, alone, atol=1e-4)


def test_crops_file_keeps_order_and_content(tmp_path):
    record = {"path": "a.jpg", "item_id": "id_1", "variant": "01", "category": "Tees"}
    images = [picture(i) for i in range(3)]
    write_crops(tmp_path / "c.zip", [("train", record, images[0]), ("val_query", record, images[1]), ("train", record, images[2])])
    crops = Crops(tmp_path / "c.zip", "train")
    assert len(crops) == 2 and crops.records[0]["item_id"] == "id_1"
    for stored, original in zip(crops, (images[0], images[2])):
        assert np.abs(stored.astype(int) - original).mean() < 5  # JPEG changes the values a little
    with pytest.raises(ValueError):
        Crops(tmp_path / "c.zip", "test")


def test_search_finds_the_photo_and_lists_each_item_once(net, monkeypatch):
    photos = [picture(i, 256, 256) for i in range(6)]
    box = (60, 20, 200, 240)
    records = [{"path": f"{i}.jpg", "item_id": f"id_{i // 2}", "variant": "01", "category": "Tees"} for i in range(6)]
    embeddings = cnn.embed(net, [p[20:240, 60:200] for p in photos])
    monkeypatch.setattr(cnn, "load_finetuned", lambda: (net, "x"))
    monkeypatch.setattr(cnn, "load_catalogue", lambda: {"records": records, "embeddings": embeddings})
    found = cnn.search(photos[4], box, k=10)
    assert found["box"] == box and found["route"] == "manual box" and isinstance(found["garment_type"], str)
    assert found["results"][0]["photo"] == "4.jpg" and found["results"][0]["score"] == pytest.approx(1, abs=1e-3)
    assert sorted(r["item_id"] for r in found["results"]) == ["id_0", "id_1", "id_2"]
    assert found["results"][0]["inliers"] is None
    assert cnn.search(photos[4])["route"] in ("plain background", "person", "no person")


def test_a_catalogue_of_another_model_is_refused(net, monkeypatch, tmp_path):
    import joblib
    joblib.dump({"records": [], "embeddings": np.zeros((0, 512)), "model_id": "old"}, tmp_path / "c.joblib")
    monkeypatch.setattr(cnn, "CATALOGUE", tmp_path / "c.joblib")
    monkeypatch.setattr(cnn, "load_finetuned", lambda: (net, "new"))
    cnn.load_catalogue.cache_clear()
    with pytest.raises(RuntimeError, match="another model"):
        cnn.load_catalogue()
