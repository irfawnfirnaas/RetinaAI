# RetinaAI Frontend

> **An Explainable Deep Learning System for Diabetic Retinopathy Severity Grading and Retinal Lesion Localization.**

*Research Prototype Notice: RetinaAI is an academic research screening interface. It is not a clinically validated diagnostic system and must not be used for medical diagnosis or treatment decisions.*

## Tech Stack

- **Framework:** React 18, TypeScript, Vite
- **Styling:** Tailwind CSS + CSS Custom Properties (`src/styles/tokens.css`)
- **Routing:** React Router v6
- **Data & API:** Axios + TanStack Query v5
- **Charts:** Recharts
- **Forms & Validation:** React Hook Form + Zod
- **Icons:** Lucide React
- **Testing:** Vitest + React Testing Library + jsdom

## Setup & Local Development

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
   *(On Windows PowerShell with restricted script policies, use `npm.cmd install`.)*
3. Start the development server:
   ```bash
   npm run dev
   ```

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | FastAPI backend origin (no trailing slash). |
| `VITE_USE_MOCK_API` | `true` | Uses isolated development sample records (`src/mocks/`) when `true`; routes all calls to FastAPI when `false`. |

## FastAPI Integration Contract

Expected backend endpoints:

- `GET /api/v1/health` — Backend readiness check (`{ status, service, version }`).
- `POST /api/v1/screenings` — Multipart upload (`file` field) returning `{ screening_id, status }`.
- `GET /api/v1/screenings/{screening_id}` — Screening record, DR grade & probabilities, lesion mask URLs, and Grad-CAM URLs (polled automatically while `queued` or `processing`).
- `GET /api/v1/screenings` — Paginated screening list with `page`, `page_size`, `search`, `grade`, `status` query params plus `grade_distribution` and `status_counts`.
- `GET /api/v1/screenings/{screening_id}/report` — Structured report payload with optional `download_pdf_url`.

## Scripts

- `npm run dev` — Start Vite dev server
- `npm run build` — Run TypeScript typecheck (`tsc -b`) and production Vite build
- `npm run test` — Execute Vitest test suite
