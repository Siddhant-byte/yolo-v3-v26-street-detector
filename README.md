# YOLO (v3 → v26) Street Object Detection App

Group AI/ML project comparing legacy **YOLOv3** with modern **Ultralytics YOLO26** (`n/s/m/l/x`) on street-scene object detection using **Transfer Learning** (COCO-pretrained weights).

- **Docs reference:** [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26)
- **Start here (new members):** [ONBOARDING.md](ONBOARDING.md)
- **Team guide:** [PROJECT_LEAD_GUIDE.md](PROJECT_LEAD_GUIDE.md)
- **Contribution rules:** [CONTRIBUTING.md](CONTRIBUTING.md)

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/Siddhant-byte/yolo-v3-v26-street-detector.git
cd yolo-v3-v26-street-detector

# 2. Create & activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app/main.py
```

## Model Setup

### YOLO26 (Automatic)
Ultralytics downloads `yolo26n.pt` (and `s/m/l/x` variants) automatically on first inference. **Do not commit `*.pt` files.**

### YOLOv3 (Optional / Local Only)
Because `yolov3.weights` is ~242 MB, it is gitignored. To enable YOLOv3 locally, place these three files inside `weights/`:
- `weights/coco.names`
- `weights/yolov3.cfg`
- `weights/yolov3.weights`

## Project Structure

```text
├── .github/PULL_REQUEST_TEMPLATE.md
├── app/main.py                  # Streamlit UI
├── docs/
│   ├── research_v3_vs_v26.md    # Transfer learning & architecture comparison
│   └── benchmarks.md            # Latency & detection comparison table
├── sample_images/               # Small street images for testing
├── src/
│   ├── models/                  # Shared detector interface + YOLOv3/YOLO26 wrappers
│   └── utils/visualization.py   # Bounding box drawing helper
├── tests/test_detectors.py      # Unit/smoke tests
├── weights/                     # Local model weights (gitignored)
├── CONTRIBUTING.md
├── PROJECT_LEAD_GUIDE.md
└── requirements.txt
```

## Run Tests

```bash
pytest
```
