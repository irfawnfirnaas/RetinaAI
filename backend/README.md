# RetinaAI Backend

FastAPI backend for **RetinaAI — An Explainable Deep Learning System for Diabetic Retinopathy Severity Grading and Retinal Lesion Localization**.

> **Research Prototype Disclaimer:** RetinaAI is developed strictly for academic research and demonstration. It is not a clinically validated diagnostic system and must not replace evaluation by a qualified ophthalmologist.

## Architecture

- **Framework:** FastAPI + Pydantic v2 + Async Motor (MongoDB)
- **Deep Learning:** PyTorch + `timm` (`EfficientNet-B3`), modular 2D `U-Net`, and `Grad-CAM`
- **Image Processing:** Pillow + NumPy (EXIF-normalized RGB conversion, gradability assessment, training-consistent normalization)
- **Reporting:** ReportLab PDF generation (`GET /api/v1/screenings/{id}/report/pdf`) + JSON report contract (`GET /api/v1/screenings/{id}/report`)

## Setup (Local Windows / Python 3.13)

1. Create and activate the virtual environment:
   ```powershell
   cd g:\Navigate\RetinaAI\backend
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install --default-timeout=120 -r requirements.txt
   ```
3. Configure environment variables:
   ```powershell
   copy .env.example .env
   ```
   Ensure MongoDB is running locally (default `mongodb://localhost:27017`).

4. Add trained PyTorch checkpoints from Google Colab when ready:
   - `EFFICIENTNET_WEIGHTS_PATH=./weights/efficientnet_b3_dr.pth`
   - `UNET_WEIGHTS_PATH=./weights/unet_lesions.pth`
   *(If weights are not present, the API safely reports model unavailability and never fabricates predictions.)*

5. Run the API server:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

6. Run backend tests:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## API Endpoints (`/api/v1`)

- `GET /api/v1/health` — API, MongoDB, and model loading diagnostics
- `POST /api/v1/screenings` — Multipart fundus upload (`file` field)
- `GET /api/v1/screenings/{screening_id}` — Screening status, DR grading, lesion overlays, Grad-CAM URLs
- `GET /api/v1/screenings/{screening_id}/assets/{asset_type}` — Path-safe image & mask serving
- `GET /api/v1/screenings` — Paginated screening history with search, grade, status, and date filters
- `GET /api/v1/screenings/{screening_id}/report` — JSON report payload (`?format=pdf` for PDF bytes)
- `GET /api/v1/screenings/{screening_id}/report/pdf` — Downloadable PDF report
