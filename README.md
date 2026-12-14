# LibreYOLO Model Verifier

Browser UI to **compare** detection checkpoints side-by-side, **smoke-test** load/infer health, and **live-preview** camera or uploaded video with annotated frames.

Stack: FastAPI backend + Vite/React frontend (no Next.js). Japanese lab-style UI with IBM Plex and teal accent.

## Features

| Tab | Purpose |
|-----|---------|
| **比較 (Compare)** | Upload an image; run selected presets one after another; view annotated JPEGs, timings, and detections. |
| **スモークテスト (Smoke)** | Load + infer each selected model (default sample image or optional upload); tabular pass/fail. |
| **ライブ (Live)** | Webcam (client JPEG over WebSocket) or uploaded video (server-driven frames); one live session at a time. |

## Prerequisites

- Python 3.11+
- Node.js 20+ (for frontend)
- `libreyolo` (installed with the backend package)

Optional families:

```bash
pip install "libreyolo[rfdetr]"   # RF-DETR checkpoints
```

**Notes**

- The first run may download large checkpoint files; allow time on a cold start.
- CPU inference can be slow; GPU is used when available.
- Automated tests mock inference so CI does not require multi-GB downloads.

## Backend

From the repository root (after editable install):

```bash
cd backend && pip install -e ".[dev]"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8765
```

API listens on `http://127.0.0.1:8765`.

## Frontend

```bash
cd frontend && npm install && npm run dev -- --host 127.0.0.1 --port 5177
```

Open `http://127.0.0.1:5177`. Vite proxies `/api` (including WebSocket `/api/live`) to port **8765**.

## Run both (optional)

```bash
chmod +x scripts/dev.sh
./scripts/dev.sh
```

## Single process (API + built UI)

```bash
cd frontend && npm run build
cd ../backend && uvicorn backend.app.main:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`. The API and SPA share one origin (needed for Live WebSocket without the Vite proxy).

## Tests

```bash
cd backend && python3 -m pytest tests/ -v
cd ../frontend && npm run build
```

## Project layout

- `backend/app/` — FastAPI routes (`compare`, `smoke`, `live`, `models`), inference, live session manager
- `frontend/src/` — React pages (`ComparePage`, `SmokePage`, `LivePage`)