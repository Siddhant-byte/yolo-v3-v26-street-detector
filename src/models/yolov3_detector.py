from pathlib import Path
import time
from typing import List
import cv2
import numpy as np

from src.models.base import BaseDetector, Detection, DetectionResult


class YOLOv3Detector(BaseDetector):
    """Legacy Darknet YOLOv3 wrapper via OpenCV DNN."""

    def __init__(
        self,
        weights_dir: str = "weights",
        nms_threshold: float = 0.4,
    ) -> None:
        base = Path(weights_dir)
        self.cfg_path = base / "yolov3.cfg"
        self.weights_path = base / "yolov3.weights"
        self.names_path = base / "coco.names"
        self.nms_threshold = nms_threshold

        missing = [
            str(p) for p in (self.cfg_path, self.weights_path, self.names_path) if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing YOLOv3 files: {', '.join(missing)}. "
                "Place yolov3.cfg, yolov3.weights, and coco.names in weights/."
            )

        self.classes = [
            line.strip()
            for line in self.names_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.net = cv2.dnn.readNetFromDarknet(str(self.cfg_path), str(self.weights_path))
        layer_names = self.net.getLayerNames()
        self.output_layers = [
            layer_names[i - 1] for i in self.net.getUnconnectedOutLayers().flatten()
        ]

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
    ) -> DetectionResult:
        height, width = image_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image_bgr, scalefactor=1 / 255.0, size=(416, 416), swapRB=True, crop=False
        )

        start = time.perf_counter()
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        latency_ms = (time.perf_counter() - start) * 1000.0

        boxes_xywh: List[List[int]] = []
        confidences: List[float] = []
        class_ids: List[int] = []

        for output in outputs:
            for det in output:
                scores = det[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence >= conf_threshold:
                    cx, cy, w, h = det[:4] * np.array([width, height, width, height])
                    x = int(cx - w / 2)
                    y = int(cy - h / 2)
                    boxes_xywh.append([x, y, int(w), int(h)])
                    confidences.append(confidence)
                    class_ids.append(class_id)

        detections: List[Detection] = []
        indices = cv2.dnn.NMSBoxes(boxes_xywh, confidences, conf_threshold, self.nms_threshold)
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes_xywh[i]
                label = self.classes[class_ids[i]] if class_ids[i] < len(self.classes) else str(class_ids[i])
                detections.append(
                    Detection(
                        label=label,
                        confidence=confidences[i],
                        bbox_xyxy=(max(0, x), max(0, y), min(width, x + w), min(height, y + h)),
                    )
                )

        return DetectionResult(
            model_name="yolov3",
            detections=detections,
            latency_ms=latency_ms,
        )
