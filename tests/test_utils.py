from collections import deque

import pytest
from PIL import Image

import numpy as np

from utils import (
    BIN_GUIDANCE,
    CLASS_NAMES,
    decode_image,
    predict_image,
    predict_video_crop,
    process_video_frame,
    split_records,
)


def test_decode_image_returns_rgb_224_square():
    image = Image.new("RGBA", (30, 18), (20, 40, 60, 100))
    pixels = decode_image(image)
    assert pixels.shape == (224, 224, 3)
    assert pixels.dtype.name == "float32"


def test_decode_image_rejects_invalid_bytes():
    with pytest.raises(ValueError, match="Unable to read"):
        decode_image(b"not an image")


def test_predict_image_returns_class_probabilities_and_bin_guidance():
    class FakeModel:
        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 224, 224, 3)
            return np.array([[0.01, 0.02, 0.03, 0.04, 0.85, 0.05]])

    result = predict_image(FakeModel(), np.zeros((80, 60, 3), dtype=np.uint8))
    assert result["label"] == "plastic"
    assert result["confidence"] == pytest.approx(0.85)
    assert result["bin"] == BIN_GUIDANCE["plastic"][0]
    assert set(result["probabilities"]) == set(CLASS_NAMES)


def test_video_frame_pipeline_classifies_smooths_and_annotates():
    class FakeModel:
        def predict(self, batch, verbose=0):
            return np.array([[0.01, 0.02, 0.03, 0.82, 0.07, 0.05]])

    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    annotated, result = process_video_frame(FakeModel(), frame, deque(maxlen=5))
    assert annotated.shape == frame.shape
    assert np.any(annotated != frame)
    assert result["label"] == "paper"
    assert result["bin"] == BIN_GUIDANCE["paper"][0]


def test_stratified_splits_are_disjoint_and_cover_all_records():
    records = [
        {"path": f"{label}/{index}.jpg", "label": label}
        for label in CLASS_NAMES
        for index in range(20)
    ]
    splits = split_records(records)
    paths = [{record["path"] for record in subset} for subset in splits.values()]
    assert [len(splits[key]) for key in ("train", "validation", "test")] == [84, 18, 18]
    assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])
    for partition in splits.values():
        assert {record["label"] for record in partition} == set(CLASS_NAMES)


def test_every_category_has_bin_and_recommendation():
    assert set(BIN_GUIDANCE) == set(CLASS_NAMES)
    assert all(bin_name and advice for bin_name, advice in BIN_GUIDANCE.values())

def test_blank_frame_clears_old_prediction_and_withholds_guidance():
    history = deque([np.array([1, 0, 0, 0, 0, 0])], maxlen=5)
    model = lambda batch, training: np.array([[0, 0, 0, 1, 0, 0]])
    _, result = process_video_frame(model, np.zeros((120, 160, 3), np.uint8), history)
    assert result["uncertain"]
    assert not history


def test_video_crop_withholds_previous_bin_when_item_changes():
    history = deque([np.eye(6)[0], np.eye(6)[0]], maxlen=3)
    crop = np.repeat(np.arange(224, dtype=np.uint8)[:, None, None], 224, axis=1)
    crop = np.repeat(crop, 3, axis=2)

    def model(batch, training):
        # A browser sample has already been cropped to the guide.
        assert batch.min() == 0 and batch.max() == 223
        return np.array([[0, 0, 0, 1, 0, 0]])

    assert predict_video_crop(model, crop, history)["uncertain"]
    result = predict_video_crop(model, crop, history)
    assert not result["uncertain"]
    assert result["label"] == "paper"


def test_webcam_sample_accepts_only_small_rgb_jpeg():
    from base64 import b64encode
    from io import BytesIO
    from webcam import decode_sample

    def jpeg(size):
        buf = BytesIO()
        Image.new("RGB", size, (255, 0, 0)).save(buf, format="JPEG")
        return b64encode(buf.getvalue()).decode("ascii")

    crop = decode_sample(jpeg((224, 224)))
    assert crop.shape == (224, 224, 3)
    assert crop[0, 0, 0] > 250
    for bad_sample in (jpeg((100, 140)), "a" * 200001, "invalid!"):
        with pytest.raises(ValueError):
            decode_sample(bad_sample)


def test_low_score_is_rejected_and_center_crop_ignores_edges(monkeypatch):
    monkeypatch.setattr("utils.inference_settings", lambda: {"threshold": .69, "mirror": False})
    frame = np.full((100, 200, 3), 255, np.uint8)
    frame[10:90, 60:140] = np.arange(80, dtype=np.uint8)[:, None, None]

    def model(batch, training):
        assert batch.max() < 80
        return np.array([[.68, .32, 0, 0, 0, 0]])

    _, result = process_video_frame(model, frame, deque(maxlen=5))
    assert result["uncertain"]

def test_uploaded_jpeg_matches_evaluation_pixels():
    import tensorflow as tf
    from io import BytesIO

    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (480, 640, 3), np.uint8))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    raw = buffer.getvalue()
    expected = tf.image.resize(tf.io.decode_image(raw, channels=3), (224, 224))
    np.testing.assert_allclose(decode_image(raw), expected.numpy())
