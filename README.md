# NeuroLens AI — Brain MRI Review Assistant

**Tagline:** *See the slice. Understand the flag. Verify the evidence.*

Human-in-the-loop brain MRI triage and review assistant research prototype built strictly for the approved open dataset ([Mars-Shot-X-Dataset](https://github.com/Sanvitha174/Mars-Shot-X-Dataset-/tree/main)).

> **Important Safety Notice:** This software is a **non-diagnostic research prototype**. It is not cleared by FDA, CE, or any regulatory body, must not be used for patient care, and never replaces a qualified radiologist.

## Architecture

- **`backend/`**: FastAPI REST API (`/api/v1/`), SQLAlchemy 7-entity schema (SQLite by default, PostgreSQL-ready), scan validation, Evidence Passport builder, and post-generation summary validator.
- **`ml/`**:
  - `dataset_audit.py`: Inspects the approved open dataset, audits formats/sequences/labels/duplicates, and builds a strict **patient-level** split manifest with SHA-256 hash.
  - `train_and_explain.py`: Transfer-learning baseline (`ResNet-50` or `EfficientNet-B0`) with temperature-scaling calibration and `Grad-CAM` attribution overlays.
  - `evaluate.py`: Held-out flag evaluation (TP/FP/TN/FN, sensitivity, specificity, precision, F1, AUROC, AUPRC, ECE), **0–15 LLM-as-a-judge rubric** with critical-failure gate, and **Cohen's κ** manual audit.
- **`frontend/`**: Single-file interactive web app (`index.html`) covering all 10 documented modules, ready to run standalone in any browser or talk to the FastAPI backend.
- **`tests/`**: Automated unit tests for patient-level leakage checks, summary validator guards, and Cohen's κ calculation.

## Quickstart

### 1. Run with Docker Compose
```bash
docker compose up --build
```
- Backend API & interactive Swagger docs: `http://localhost:8000/docs`
- Frontend workspace: `http://localhost:3000`

### 2. Local Python Setup (No Docker)
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 3. Inspect Approved Dataset & Run Tests
```bash
# Clone the approved open dataset first (manual step)
git clone https://github.com/Sanvitha174/Mars-Shot-X-Dataset-.git data/raw

# Audit structure and create patient-level split
python3 ml/dataset_audit.py --data-dir data/raw --out-dir artifacts

# Run unit tests
pytest tests/
```
