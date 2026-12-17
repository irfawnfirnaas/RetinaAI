# RetinaAI

**An Explainable Deep Learning System for Diabetic Retinopathy Severity Grading and Retinal Lesion Localization**

> **Research Prototype Disclaimer:** RetinaAI is developed strictly for academic research, demonstration, and evaluation. It is **not** a clinically validated diagnostic system and must not be used for medical diagnosis or clinical decision-making.

---

## Overview

RetinaAI is a full-stack retinal fundus screening application combining a React/TypeScript interface, a FastAPI + MongoDB backend, and modular PyTorch deep learning pipelines:

1. **Diabetic Retinopathy Severity Classification (`EfficientNet-B3`)**
   - Five-stage grading (`0: No DR`, `1: Mild DR`, `2: Moderate DR`, `3: Severe DR`, `4: Proliferative DR`) using `timm` `efficientnet_b3` (`300 × 300` RGB input, ImageNet normalization).
2. **Retinal Lesion Segmentation (`ResNet34-Encoder U-Net`)**
   - Multi-label 4-channel sigmoid segmentation (`512 × 512` input) localizing:
     - **Microaneurysms (`MA`)** — Red (`#EF4444`)
     - **Hemorrhages (`HE`)** — Orange (`#F97316`)
     - **Hard Exudates (`EX`)** — Yellow (`#EAB308`)
     - **Soft Exudates (`SE`)** — Cyan (`#06B6D4`)
3. **Classification Explainability (`Grad-CAM`)**
   - Spatial activation heatmaps and fundus overlays targeting `conv_head` in `EfficientNet-B3`. Grad-CAM visualizes classification evidence and is kept explicitly separate from pixel-level lesion segmentation.
4. **End-to-End Screening & Reporting**
   - Automated image quality checks (`acceptable`, `borderline`, `ungradable`), interactive zoom/pan overlay inspection, searchable screening history, and downloadable PDF screening reports.

---

## Repository Structure

```text
RetinaAI/
├── backend/                  # FastAPI REST API, MongoDB repositories, PyTorch model loaders, ReportLab PDF export
│   ├── app/
│   │   ├── api/routes/       # /api/v1/health, /screenings, /history, /reports
│   │   ├── core/             # Settings, logging, security
│   │   ├── database/         # Async Motor MongoDB client & repositories
│   │   ├── models/           # EfficientNet-B3, PretrainedEncoderUNet, Grad-CAM, startup ModelLoader
│   │   ├── schemas/          # Pydantic v2 response/request contracts
│   │   └── services/         # Image preprocessing/quality, inference orchestration, overlays, PDF reports
│   └── tests/                # FastAPI & model integration pytest suite
├── frontend/                 # React 18 + TypeScript + Vite + Tailwind CSS application
│   └── src/
│       ├── components/       # Dashboard charts, fundus dropzone, zoom/pan lesion & Grad-CAM viewers, tooltips
│       ├── layouts/          # Public landing layout & full-width app shell layout
│       ├── pages/            # Landing, Dashboard, New Screening, Screening Detail, History, Reports, About
│       ├── services/         # Axios client + TanStack Query hooks + isolated mock fallback
│       └── test/             # Vitest + React Testing Library suite
├── ml/                       # Modular PyTorch training, dataset inspection, metrics, and inference code
│   ├── architectures/        # EfficientNet-B3 & PretrainedEncoderUNet definitions
│   ├── artifacts/            # Tracked configs, splits, and JSON/CSV/PNG evaluation reports (weights ignored)
│   ├── evaluation/           # QWK, confusion matrix, OvR ROC-AUC, Dice/IoU/Precision/Recall metrics
│   ├── inference/            # Standalone classification, segmentation, Grad-CAM, and unified pipelines
│   ├── notebooks/            # Executable Google Colab training notebooks
│   ├── preprocessing/        # KaggleHub APTOS downloader, leakage-safe splitters, paired mask transforms
│   ├── tests/                # ML pipeline pytest suite
│   └── training/             # Two-stage classification & BCE+Dice segmentation trainers
├── .gitignore                # Excludes raw datasets, *.pth weights, .env files, .venv, node_modules, caches
└── README.md
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, React Router v6, Axios, TanStack Query v5, Recharts, React Hook Form + Zod, Lucide React |
| **Backend** | Python 3.13, FastAPI, Pydantic v2, Uvicorn, Async Motor (MongoDB), ReportLab, Pillow, NumPy |
| **Deep Learning** | PyTorch, Torchvision, `timm` (`efficientnet_b3`), Pretrained ResNet34 U-Net, Grad-CAM (`conv_head`), scikit-learn, Matplotlib |
| **Testing** | Pytest, Vitest, React Testing Library |

---

## Local Setup & Running the App

### Prerequisites
- **Python 3.13** (for `backend/` and `ml/`)
- **Node.js & npm** (for `frontend/`)
- **MongoDB** running locally at `mongodb://localhost:27017`

### 1. Backend Setup (`backend/`)
```powershell
cd g:\Navigate\RetinaAI\backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --default-timeout=120 -r requirements.txt
copy .env.example .env
```

Place trained checkpoints in `backend/weights/` (or configure paths in `backend/.env`):
- `backend/weights/efficientnet_b3_dr.pth` (`EFFICIENTNET_WEIGHTS_PATH`)
- `backend/weights/unet_lesions.pth` (`UNET_WEIGHTS_PATH`)

> If weights are absent, the backend starts safely, reports `loaded: false` in `/api/v1/health`, and never fabricates predictions.

Start the FastAPI server (PowerShell):
```powershell
cd g:\Navigate\RetinaAI\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- API root / Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/v1/health`

### 2. Frontend Setup (`frontend/`)
```powershell
cd g:\Navigate\RetinaAI\frontend
copy .env.example .env
npm.cmd install
```

Ensure `frontend/.env` points to your FastAPI server (`VITE_API_BASE_URL=http://localhost:8000`, `VITE_USE_MOCK_API=false` for live inference).

Start the Vite dev server (PowerShell):
```powershell
cd g:\Navigate\RetinaAI\frontend
npm.cmd run dev
```
- Application URL: `http://localhost:5173/`

*(In Windows Command Prompt `cmd.exe`, use `cd /d g:\Navigate\RetinaAI\...` and plain `npm run dev`.)*

---

## REST API Endpoints (`/api/v1`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | API readiness, MongoDB connection status, and loaded model status |
| `POST` | `/api/v1/screenings` | Upload fundus image (`multipart/form-data`, JPG/JPEG/PNG) and queue screening |
| `GET` | `/api/v1/screenings/{screening_id}` | Poll/retrieve DR grade, class probabilities, lesion masks, and Grad-CAM URLs |
| `GET` | `/api/v1/screenings/{screening_id}/assets/{asset_type}` | Serve uploaded fundus, lesion mask layers, and Grad-CAM images |
| `GET` | `/api/v1/screenings` | Paginated screening history with search, grade, status, and date filters |
| `GET` | `/api/v1/screenings/{screening_id}/report` | Structured screening report JSON (`?format=pdf` for PDF stream) |
| `GET` | `/api/v1/screenings/{screening_id}/report/pdf` | Downloadable PDF research screening report |

---

## ML Training Notebooks & Baseline Results

Raw datasets (`APTOS 2019` and `IDRiD`) and `.pth` checkpoints are excluded from Git via [.gitignore](.gitignore). Training notebooks live in `ml/notebooks/`:

- `ml/notebooks/RetinaAI_EfficientNet_B3_Classification.ipynb` — Two-stage APTOS 2019 pretraining (frozen-backbone warmup + partial fine-tuning) and IDRiD cross-evaluation.
- `ml/notebooks/RetinaAI_EfficientNet_B3_IDRiD_FineTuning.ipynb` — Domain fine-tuning on IDRiD `B. Disease Grading` (`413` train/val split, keeping `103` official test images strictly held out).
- `ml/notebooks/RetinaAI_UNet_Lesion_Segmentation.ipynb` — Multi-label 4-channel ResNet34-UNet training on IDRiD `A. Segmentation` (`54` train images, keeping official testing set held out, excluding corrupted `IDRiD_81_EX.tif`).

### Recorded Baseline Evaluation Artifacts
- **IDRiD Disease Grading Fine-Tuned Baseline (`ml/artifacts/classification/evaluation/idrid_tuned_report.json`, `n=103` held-out test):**
  - Quadratic Weighted Kappa: `0.5457` | Accuracy: `48.54%` | Macro OvR ROC-AUC: `0.7564`
- **IDRiD Lesion Segmentation Local CPU Baseline (`ml/artifacts/unet/evaluation/segmentation_evaluation_report.json`, `n=26` valid held-out test):**
  - Hard Exudates Dice: `0.5181` (Recall `0.7498`) | Soft Exudates Dice: `0.1183` (Recall `0.5210`) | Mean Dice: `0.1595` *(trained on 4-core CPU; full Colab GPU training is recommended to improve sparse microaneurysm/hemorrhage segmentation).*

---

## Running Tests

```powershell
# Backend API & model tests
cd g:\Navigate\RetinaAI\backend
.\.venv\Scripts\python.exe -m pytest -v

# ML architecture, dataset & Grad-CAM tests
cd g:\Navigate\RetinaAI
backend\.venv\Scripts\python.exe -m pytest ml\tests -q

# Frontend unit & component tests
cd g:\Navigate\RetinaAI\frontend
npm.cmd test
```
