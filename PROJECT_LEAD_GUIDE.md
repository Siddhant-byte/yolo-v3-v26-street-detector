# Project Lead Guide: YOLO (v3 → v26) Street Object Detection App

> **Reference:** [Ultralytics YOLO26 Docs](https://docs.ultralytics.com/models/yolo26)  
> **Source Notes:** *AI and DL using TF-06Dec(E)* — Pages 6–8 (Transfer Learning, YOLO overview, Vibe Code App brief, Group Task)

---

## 1. Project Objective

Build and deploy a **Street Image Object Detection & Comparison App** powered by open-source YOLO models (**YOLOv3 → YOLO26**), leveraging **Transfer Learning** (COCO-pretrained weights and biases).

Users should be able to:
1. Upload a street image (traffic lights, cars, pedestrians, dogs, road signs, etc.).
2. Select a YOLO model variant (e.g., legacy **YOLOv3** vs. **YOLO26** `n/s/m/l/x`).
3. View bounding boxes, class labels, confidence scores, and **side-by-side performance metrics** (inference latency, detected object counts, confidence).

### Core Concepts from Class Notes (Pages 6–8)
- **Transfer Learning:** Reuse a model trained on a large dataset (COCO, 80 classes) as the starting point for our street detection task—instead of training from scratch.
- **YOLO (You Only Look Once):** Single-stage real-time object detection model.
- **Model "Intelligence":** Pre-trained parameters (weights & biases), e.g., `yolov3.weights` (~242 MB + `yolov3.cfg` + `coco.names`) vs. modern Ultralytics `yolo26n.pt`–`yolo26x.pt` (native end-to-end inference, lighter detection head, 40.9–57.5 mAP on COCO, up to 43% faster CPU ONNX inference than YOLO11n).
- **Research & AI-Assisted Development:** Use Kaggle, YouTube, official Ultralytics docs, and AI coding assistants (ChatGPT, Claude, Gemini) to understand architectures and build fast.

---

## 2. Team Structure & Role Ownership

Based on the group list in the PDF notes (adapt names if your group composition changes):

| Track / Role | Responsibilities | Suggested Deliverable |
| :--- | :--- | :--- |
| **Tech Lead / Repo Maintainer** | Set up GitHub repo, branch protection, PR reviews, merge coordination, final integration | Working repo, CI checks, merged `main` branch |
| **Research & Benchmarking** | Study YOLOv3 vs. YOLO26 architecture & transfer learning; compare mAP, latency, model size, and CPU/GPU speed | `docs/research_v3_vs_v26.md` + benchmark CSV |
| **Model & Inference Engine** | Write clean Python wrappers for YOLOv3 (`.cfg`/`.weights`/`coco.names`) and YOLO26 (`ultralytics`) | `src/models/yolov3_detector.py`, `src/models/yolo26_detector.py` |
| **App / Frontend (UI)** | Build the upload interface (Streamlit or Gradio recommended) with model selector, side-by-side output, and metrics panel | `app/main.py` |
| **Data, Testing & QA** | Curate legal/open street test images (day, night, crowded, blurry); test all models; log edge cases | `tests/` + `sample_images/` (small subset) + test report |
| **Docs & Presentation** | Maintain `README.md`, setup instructions, screenshots, demo flow, and final presentation deck | `README.md`, `docs/DEMO.md` |

> **Team Roster from Notes:** Indranil (group lead in notes), Ritesh, Prachi, Lakshmi, Pallavi, Rahul — plus other nominated leads/members (Mayank, Palash, Ranjeet, Ravi, Rishi Chand) across the class groups. Assign 1 primary owner per track above inside your GitHub Issues board.

---

## 3. Repository Setup (Tech Lead Checklist)

### Step 1: Create the GitHub Repository
1. Go to GitHub → **New Repository**.
2. Suggested name: `yolo-v3-v26-street-detector`
3. Visibility: **Public** (or **Private** if your instructor requires it).
4. Initialize with:
   - `README.md`
   - `.gitignore` (template: **Python**)
   - License: **MIT**
5. Add all group members as **Collaborators** (*Settings → Collaborators → Add people*).

### Step 2: Recommended Folder Structure
```text
yolo-v3-v26-street-detector/
├── .github/
│   └── PULL_REQUEST_TEMPLATE.md
├── app/
│   └── main.py                    # Streamlit/Gradio UI
├── docs/
│   ├── research_v3_vs_v26.md      # Architecture & transfer learning notes
│   ├── benchmarks.md              # Latency, detection counts, mAP comparison
│   └── DEMO.md                    # Presentation script & screenshots
├── sample_images/                 # 5–10 small street test images (< 2 MB each)
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── base.py                # Common detector interface
│   │   ├── yolov3_detector.py     # Legacy YOLOv3 wrapper (.cfg/.weights)
│   │   └── yolo26_detector.py     # Ultralytics YOLO26 wrapper
│   └── utils/
│       ├── visualization.py       # Bounding box drawing helpers
│       └── metrics.py             # Timing & detection summary helpers
├── tests/
│   └── test_detectors.py          # Smoke tests for inference output format
├── weights/                       # GITIGNORED! Download scripts only
│   └── .gitkeep
├── .gitignore
├── requirements.txt
├── CONTRIBUTING.md
└── README.md
```

### Step 3: Critical `.gitignore` Rules
**Never commit model weights, datasets, or virtual environments to GitHub!**  
`yolov3.weights` alone is ~242 MB (over GitHub's 100 MB file limit). Add this to `.gitignore`:

```gitignore
# Python
__pycache__/
*.py[cod]
.venv/
venv/

# Model weights & training runs (DO NOT COMMIT)
weights/*.weights
weights/*.pt
weights/*.onnx
*.pt
*.weights
runs/

# Local data / uploads / caches
data/
uploads/
*.tmp

# Environment & IDE
.env
.vscode/
.idea/
.DS_Store
```

### Step 4: Protect `main` Branch
Go to *Settings → Branches → Add branch ruleset*:
- Target branch: `main`
- ✅ Require a pull request before merging (at least **1 approval**).
- ✅ Require conversation resolution before merging.
- ✅ Block force pushes and deletions.

---

## 4. Technical Stack & Quickstart Commands

### Base `requirements.txt`
```txt
ultralytics
opencv-python
numpy
pillow
streamlit
pandas
pytest
```

### Verify YOLO26 Works Locally (Every Member)
```bash
# 1. Clone the repository
git clone https://github.com/<your-org-or-username>/yolo-v3-v26-street-detector.git
cd yolo-v3-v26-street-detector

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Smoke test YOLO26 (downloads yolo26n.pt automatically on first run)
yolo predict model=yolo26n.pt source="https://ultralytics.com/images/bus.jpg"
```

### Minimal Python API Pattern for YOLO26
```python
from ultralytics import YOLO
import time

model = YOLO("yolo26n.pt")  # Also supports: yolo26s/m/l/x.pt

start = time.perf_counter()
results = model("sample_images/street_01.jpg")
latency_ms = (time.perf_counter() - start) * 1000

for box in results[0].boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    xyxy = box.xyxy[0].tolist()
    label = model.names[cls_id]
    print(label, f"{conf:.2f}", xyxy)

print(f"Inference time: {latency_ms:.1f} ms")
```

### Handling Legacy YOLOv3 Weights
Since `yolov3.weights` (~242 MB) cannot live in Git:
- Store `yolov3.cfg` and `coco.names` in `weights/` (or download all three via a helper script `scripts/download_weights.py`).
- Document the download source in `README.md` so every member can fetch `yolov3.weights` locally into `weights/`.
- Use OpenCV DNN (`cv2.dnn.readNetFromDarknet`) so no heavy legacy framework setup is required.

---

## 5. Git & Contribution Workflow (Mandatory for All Members)

1. **No direct pushes to `main`.** Always work on a feature branch.
2. **Pick an Issue first.** Move it to *In Progress* on GitHub Projects before coding.
3. **Branch naming convention:**
   - `feat/<short-name>` — new feature (e.g., `feat/yolo26-wrapper`)
   - `fix/<short-name>` — bug fix (e.g., `fix/box-label-overlap`)
   - `docs/<short-name>` — research/documentation (e.g., `docs/v3-vs-v26-notes`)
   - `test/<short-name>` — tests or benchmark scripts
4. **Daily sync before starting work:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/your-task
   ```
5. **Commit clean, small changes:**
   ```bash
   git status
   git add <specific-files>
   git commit -m "feat: add YOLO26 inference wrapper with latency metric"
   git push -u origin feat/your-task
   ```
6. **Open a Pull Request (PR):**
   - Link the related Issue (`Closes #<issue-number>`).
   - Briefly state **what changed**, **how you tested it**, and include a screenshot if it touches the UI.
   - Request a review from the Tech Lead or another teammate.
   - Delete your feature branch after merge.

---

## 6. Milestone Roadmap

| Phase | Goal | Done Criteria |
| :--- | :--- | :--- |
| **Phase 1: Setup & Research** | Repo live, environment works for everyone, YOLOv3 vs. YOLO26 research notes merged | Every member has run `yolo predict` locally; `docs/research_v3_vs_v26.md` merged |
| **Phase 2: Core Detectors** | Standard detector interface + YOLOv3 & YOLO26 wrappers | Both return the same JSON/dict schema: `[{label, confidence, bbox_xyxy}]` + `latency_ms` |
| **Phase 3: Street Detection App** | Working web UI (Streamlit/Gradio) | Upload street image → pick YOLOv3 / YOLO26 (`n/s/m/l/x`) → see boxes & side-by-side metrics |
| **Phase 4: Benchmarking & QA** | Test on 5–10 varied street images (day/night/crowd) | `docs/benchmarks.md` table filled with real numbers; no crashes on large/corrupt uploads |
| **Phase 5: Polish & Demo** | Clean `README.md`, live demo script, optional deployment (Streamlit Community Cloud / Hugging Face Spaces) | Full end-to-end demo tested from a fresh clone |

---

## 7. Team Definition of Done (PR Checklist)

Before requesting a PR review, confirm:
- [ ] Code runs cleanly inside `.venv` using only packages in `requirements.txt`.
- [ ] No `.weights`, `.pt`, `.onnx`, or large raw datasets are staged in Git.
- [ ] Tested on at least 1 street image (include screenshot/output in PR description).
- [ ] Code follows the shared detector output format so the UI never breaks.
- [ ] No secrets or API keys committed.

---

## 8. First Action Items (Do Today)

1. **Tech Lead:** Create the GitHub repo, add `.gitignore`, `requirements.txt`, and invite teammates.
2. **All Members:** Create GitHub issues for your assigned track, clone the repo, and verify `yolo26n.pt` inference runs on your machine.
3. **Research Lead:** Start `docs/research_v3_vs_v26.md` covering transfer learning, COCO pretrained weights, and what changed from YOLOv3 to YOLO26.
