# Group Member Onboarding Guide

Welcome to the **YOLO (v3 → v26) Street Object Detection** group project!  
Follow this guide once to get set up, run the app locally, and make your first contribution.

- **Repository:** https://github.com/Siddhant-byte/yolo-v3-v26-street-detector
- **Ultralytics YOLO26 Docs:** https://docs.ultralytics.com/models/yolo26
- **Contribution Rules:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Lead Plan & Roadmap:** [PROJECT_LEAD_GUIDE.md](PROJECT_LEAD_GUIDE.md)

---

## Step 1: Prerequisites

Make sure you have:
- A **GitHub account** (send your username to the repo lead so you can be added as a collaborator).
- **Git** installed (`git --version`).
- **Python 3.10+** installed (`python --version`).
- **VS Code** (or your preferred editor).

---

## Step 2: Accept the Invite & Clone the Repo

1. Open your email or GitHub notifications and accept the collaborator invite for `Siddhant-byte/yolo-v3-v26-street-detector`.
2. Clone the repository to your machine:
   ```bash
   git clone https://github.com/Siddhant-byte/yolo-v3-v26-street-detector.git
   cd yolo-v3-v26-street-detector
   ```

---

## Step 3: Set Up Your Python Environment

Create and activate a virtual environment so packages don't conflict with anything else on your laptop:

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Step 4: Verify Everything Works

### A. Run Unit Tests
```bash
pytest
```
You should see both tests in `tests/test_detectors.py` pass.

### B. Test YOLO26 Inference
Ultralytics downloads `yolo26n.pt` automatically on first run:
```bash
yolo predict model=yolo26n.pt source="https://ultralytics.com/images/bus.jpg"
```

### C. Launch the Streamlit App
```bash
streamlit run app/main.py
```
Open the local URL shown in your terminal, upload a street image, and try `yolo26n.pt`!

### D. Optional: Enable Legacy YOLOv3 Locally
Because `yolov3.weights` (~242 MB) exceeds GitHub's file size limit, it is **not** stored in the repo. If you are working on YOLOv3 comparison/benchmarking, place these three files inside `weights/`:
- `weights/coco.names`
- `weights/yolov3.cfg`
- `weights/yolov3.weights`

*(They are already listed in `.gitignore`, so Git will never upload them.)*

---

## Step 5: Pick Your Task & Make Your First PR

1. Go to the **Issues** tab on GitHub and assign yourself to an open task in your track:
   - **Research & Benchmarking:** Compare YOLOv3 vs. YOLO26 (`docs/research_v3_vs_v26.md` & `docs/benchmarks.md`).
   - **Model & Inference Engine:** Improve `src/models/yolo26_detector.py` and `src/models/yolov3_detector.py`.
   - **App / Frontend (UI):** Upgrade `app/main.py` (e.g., side-by-side comparison mode, downloadable results).
   - **Data, Testing & QA:** Add small open street images to `sample_images/` and expand `tests/test_detectors.py`.
   - **Docs & Demo:** Polish `README.md` and prepare `docs/DEMO.md` with screenshots.
2. Always work on a **new branch** (never push directly to `main`):
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/short-description
   ```
   Use prefixes: `feat/`, `fix/`, `docs/`, `test/`.
3. Make your changes, test locally (`pytest` / `streamlit run app/main.py`), then commit and push:
   ```bash
   git status
   git add <your-files>
   git commit -m "feat: describe your change"
   git push -u origin feat/short-description
   ```
4. Open a **Pull Request (PR)** on GitHub:
   - Fill out the PR template and link the issue (`Closes #<issue-number>`).
   - Attach a screenshot if you changed the UI.
   - Wait for at least **1 review** before merging.

---

## Ground Rules (Please Read)

- **Do NOT commit:** `*.pt`, `*.weights`, `*.onnx`, `.venv/`, `runs/`, or large datasets.
- **Keep the detector interface consistent:** Any model wrapper must return `DetectionResult` from `src/models/base.py`.
- **Ask early:** Comment on your GitHub Issue if you're blocked or unsure about an approach.
- **Use AI assistants smartly:** Feel free to use ChatGPT, Claude, or Gemini to learn YOLO concepts and debug—always verify your code runs locally before opening a PR.

---

## Quick Troubleshooting

| Issue | Fix |
| :--- | :--- |
| `Permission denied` when pushing | Make sure you accepted the collaborator invite and are authenticated with GitHub. |
| PowerShell blocks `.venv\Scripts\Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. |
| `streamlit: command not found` | Activate `.venv` first, then run `pip install -r requirements.txt`. |
| `Missing YOLOv3 files` error in app | Only needed for YOLOv3—use `yolo26n.pt` (auto-downloads) or place YOLOv3 files in `weights/`. |
