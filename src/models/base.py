from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class DetectionResult:
    model_name: str
    detections: List[Detection]
    latency_ms: float


class BaseDetector(ABC):
    """Common interface for all YOLO model wrappers (v3 -> v26)."""

    @abstractmethod
    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
    ) -> DetectionResult:
        """Run object detection on a BGR numpy image."""
        raise NotImplementedError
