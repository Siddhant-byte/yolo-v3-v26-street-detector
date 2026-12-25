# Contributing Guidelines

Welcome to the **YOLO (v3 → v26) Street Object Detection** group project!

## Workflow

1. **Do not push directly to `main`.**
2. Claim or create a GitHub Issue for your task.
3. Sync `main` and create a feature branch:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/your-task-name
   ```
   Branch prefixes: `feat/`, `fix/`, `docs/`, `test/`.
4. Keep commits small and clear:
   ```bash
   git add <files>
   git commit -m "feat: short summary of change"
   git push -u origin feat/your-task-name
   ```
5. Open a Pull Request linking your Issue (`Closes #<id>`) and request at least 1 review.

## Important Rules

- **Never commit model weights** (`*.weights`, `*.pt`, `*.onnx`), virtual environments (`.venv/`), or large datasets.
- **Follow the shared detector output schema** in `src/models/base.py` so the UI works consistently across YOLOv3 and YOLO26.
- **Test locally** with `pytest` and run `streamlit run app/main.py` before opening a UI PR.
