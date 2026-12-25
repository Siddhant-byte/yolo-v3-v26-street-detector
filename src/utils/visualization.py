from typing import List
import cv2
import numpy as np

from src.models.base import Detection


def draw_detections(image_bgr: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels onto a copy of a BGR image."""
    annotated = image_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = (0, 200, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{det.label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            annotated,
            text,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return annotated
