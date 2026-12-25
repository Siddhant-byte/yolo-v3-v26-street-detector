import numpy as np

from src.models.base import Detection, DetectionResult
from src.utils.visualization import draw_detections


def test_detection_schema():
    det = Detection(label="car", confidence=0.91, bbox_xyxy=(10, 20, 100, 120))
    res = DetectionResult(model_name="yolo26n.pt", detections=[det], latency_ms=12.5)
    assert res.model_name == "yolo26n.pt"
    assert len(res.detections) == 1
    assert res.detections[0].label == "car"


def test_draw_detections_preserves_shape():
    blank = np.zeros((200, 300, 3), dtype=np.uint8)
    det = Detection(label="person", confidence=0.88, bbox_xyxy=(50, 40, 120, 180))
    out = draw_detections(blank, [det])
    assert out.shape == blank.shape
    assert not np.array_equal(out, blank)
