"""People detection using a YOLO model (ultralytics)."""

import functools
import os

from ultralytics import YOLO

MODEL_PATH = os.environ.get("YOLO_MODEL", "yolov8n.pt")
CONFIDENCE_THRESHOLD = float(os.environ.get("YOLO_CONFIDENCE", "0.25"))
PERSON_CLASS_ID = 0  # "person" in the COCO classes YOLO is trained on


@functools.cache
def load_model():
    """Load the YOLO model from ``MODEL_PATH`` once and reuse it."""
    return YOLO(MODEL_PATH)


def detect_people(image, threshold: float = CONFIDENCE_THRESHOLD) -> list[dict]:
    """Return the people YOLO finds in ``image`` (a PIL image).

    Each detection is ``{"confidence": float, "box": [x1, y1, x2, y2]}`` in
    pixel coordinates. Detections below ``threshold`` are dropped.
    """
    result = load_model().predict(image, verbose=False)[0]
    boxes = result.boxes
    detections = []
    for cls, conf, box in zip(
        boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
    ):
        if int(cls) == PERSON_CLASS_ID and conf >= threshold:
            detections.append(
                {
                    "confidence": round(float(conf), 4),
                    "box": [round(float(v), 1) for v in box],
                }
            )
    return detections


def count_people(image, threshold: float = CONFIDENCE_THRESHOLD) -> int:
    """Return the number of people YOLO detects in ``image``."""
    return len(detect_people(image, threshold))
