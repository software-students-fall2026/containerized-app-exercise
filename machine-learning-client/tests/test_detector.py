"""Tests for the YOLO people detector (the real model is never loaded)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from ml_client import detector

PERSON = 0
CAR = 2


def fake_model(rows):
    """Build a fake YOLO model whose predict() returns ``rows``.

    Each row is ``(class_id, confidence, [x1, y1, x2, y2])``.
    """
    boxes = SimpleNamespace(
        cls=np.array([r[0] for r in rows], dtype=float),
        conf=np.array([r[1] for r in rows], dtype=float),
        xyxy=np.array([r[2] for r in rows], dtype=float).reshape(-1, 4),
    )
    model = MagicMock()
    model.predict.return_value = [SimpleNamespace(boxes=boxes)]
    return model


@pytest.fixture(name="image")
def fixture_image():
    """A blank test image."""
    return Image.new("RGB", (64, 48))


@pytest.fixture(name="use_model")
def fixture_use_model(monkeypatch):
    """Replace load_model() with one returning a fake model."""

    def _use(rows):
        model = fake_model(rows)
        monkeypatch.setattr(detector, "load_model", lambda: model)
        return model

    return _use


def test_detect_people_returns_people_only(use_model, image):
    """Non-person detections are ignored."""
    use_model(
        [
            (PERSON, 0.9, [1, 2, 30, 40]),
            (CAR, 0.95, [5, 5, 20, 20]),
            (PERSON, 0.6, [10.04, 20.06, 50, 60]),
        ]
    )
    assert detector.detect_people(image) == [
        {"confidence": 0.9, "box": [1.0, 2.0, 30.0, 40.0]},
        {"confidence": 0.6, "box": [10.0, 20.1, 50.0, 60.0]},
    ]


def test_detect_people_applies_threshold(use_model, image):
    """Detections below the threshold are dropped; equal ones are kept."""
    use_model(
        [
            (PERSON, 0.49, [0, 0, 1, 1]),
            (PERSON, 0.5, [0, 0, 2, 2]),
            (PERSON, 0.8, [0, 0, 3, 3]),
        ]
    )
    confidences = [d["confidence"] for d in detector.detect_people(image, 0.5)]
    assert confidences == [0.5, 0.8]


def test_detect_people_with_no_detections(use_model, image):
    """An image with nobody in it gives an empty list."""
    use_model([])
    assert not detector.detect_people(image)


def test_detect_people_passes_image_to_model(use_model, image):
    """The image is handed to the model's predict()."""
    model = use_model([])
    detector.detect_people(image)
    model.predict.assert_called_once_with(image, verbose=False)


def test_count_people(use_model, image):
    """count_people() is the number of people detected."""
    use_model(
        [
            (PERSON, 0.9, [0, 0, 1, 1]),
            (PERSON, 0.7, [0, 0, 1, 1]),
            (CAR, 0.9, [0, 0, 1, 1]),
            (PERSON, 0.1, [0, 0, 1, 1]),
        ]
    )
    assert detector.count_people(image) == 2


def test_load_model_loads_once(monkeypatch):
    """The YOLO weights are loaded once and then reused."""
    yolo = MagicMock()
    monkeypatch.setattr(detector, "YOLO", yolo)
    detector.load_model.cache_clear()
    try:
        first = detector.load_model()
        second = detector.load_model()
    finally:
        detector.load_model.cache_clear()
    yolo.assert_called_once_with(detector.MODEL_PATH)
    assert first is second
