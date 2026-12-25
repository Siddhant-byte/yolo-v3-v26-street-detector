import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.yolo26_detector import YOLO26Detector
from src.models.yolov3_detector import YOLOv3Detector
from src.utils.visualization import draw_detections

st.set_page_config(page_title="YOLO v3 → v26 Street Detector", layout="wide")
st.title("YOLO (v3 → v26) Street Object Detection")
st.caption("Upload a street image and compare object detection performance across YOLO models.")

MODEL_OPTIONS = [
    "yolo26n.pt",
    "yolo26s.pt",
    "yolo26m.pt",
    "yolo26l.pt",
    "yolo26x.pt",
    "yolov3 (local weights/)",
]


@st.cache_resource
def load_detector(model_choice: str):
    if model_choice.startswith("yolov3"):
        return YOLOv3Detector(weights_dir=str(ROOT / "weights"))
    return YOLO26Detector(weights_name=model_choice)


with st.sidebar:
    st.header("Model Settings")
    model_choice = st.selectbox("Select Model", MODEL_OPTIONS, index=0)
    conf_threshold = st.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)

uploaded = st.file_uploader("Upload a street image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    pil_image = Image.open(uploaded).convert("RGB")
    rgb_np = np.array(pil_image)
    bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

    col_orig, col_det = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(rgb_np, use_container_width=True)

    with col_det:
        st.subheader(f"Detections — {model_choice}")
        try:
            detector = load_detector(model_choice)
            result = detector.predict(bgr_np, conf_threshold=conf_threshold)
            annotated_bgr = draw_detections(bgr_np, result.detections)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, use_container_width=True)

            m1, m2 = st.columns(2)
            m1.metric("Objects Detected", len(result.detections))
            m2.metric("Inference Latency", f"{result.latency_ms:.1f} ms")

            if result.detections:
                rows = [
                    {
                        "label": d.label,
                        "confidence": round(d.confidence, 3),
                        "bbox_xyxy": d.bbox_xyxy,
                    }
                    for d in result.detections
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            else:
                st.info("No objects detected above the selected confidence threshold.")
        except FileNotFoundError as exc:
            st.error(str(exc))
else:
    st.info("Upload a street image above to run object detection.")
