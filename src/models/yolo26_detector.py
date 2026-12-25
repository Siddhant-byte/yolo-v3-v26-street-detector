import time
from typing import List
import numpy as np
from ultralytics import YOLO

from src.models.base import BaseDetector, Detection, DetectionResult


class YOLO26Detector(BaseDetector):
    """Ultralytics YOLO26 detector wrapper (supports n/s/m/l/x)."""

    def __init__(self, weights_name: str = "yolo26n.pt") -> None:
        self.weights_name = weights_name
        self.model = YOLO(weights_name)

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
    ) -> DetectionResult:
        start = time.perf_counter()
        results = self.model.predict(image_bgr, conf=conf_threshold, verbose=False)
        latency_ms = (time.perf_counter() - start) * 1000.0

        detections: List[Detection] = []
        boxes = results[0].boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                label = str(self.model.names[cls_id])
                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                    )
                )

        return DetectionResult(
            model_name=self.weights_name,
            detections=detections,
            latency_ms=latency_ms,
        )
