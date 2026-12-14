# LibreYOLO Model Verifier — Design

Date: 2026-12-15  
Status: approved for spec review

## Goal

Build a browser app to verify LibreYOLO detection models:

1. **Compare** — run several models on one image and inspect boxes side by side
2. **Smoke** — load/run selected checkpoints and report success, latency, detection count
3. **Live** — stream video or webcam through one model and measure real-time behavior (FPS, inference ms, detections)

Dataset `val()` / mAP benchmarking is explicitly out of scope for v1.

## Users and success

- Primary user: someone evaluating which LibreYOLO checkpoints work and how they behave on their images/video
- Success means:
  - Selected models produce annotated images + detection lists + inference timing on one upload
  - Smoke table shows load/predict outcomes without aborting the whole batch on one failure
  - Live view shows annotated frames with FPS / inference ms / detection count, including when the machine cannot keep up

## Architecture

**FastAPI + Vite (React + TypeScript) SPA**

| Layer | Role |
|---|---|
| Backend (Python) | LibreYOLO load/cache, image compare, smoke runs, live WebSocket inference |
| Frontend (Vite React) | Three tabs: Compare, Smoke, Live |
| Transport | HTTP JSON for compare/smoke; WebSocket for live frames |

Next.js is not used: SEO/SSR is irrelevant for this internal verifier.

```
Browser (Vite SPA)
  ├─ HTTP  /api/models, /api/compare, /api/smoke
  └─ WS    /api/live
        │
        ▼
FastAPI
  └─ ModelCache (checkpoint name → loaded LibreYOLO instance)
        └─ LibreYOLO predict / stream
```

## Screens

### Compare

- Upload one image
- Multi-select models from Core presets; allow adding arbitrary checkpoint names
- Adjust shared `conf` (and `iou` where relevant)
- Results grid: annotated image, detections table, inference ms, per-model error if any

### Smoke

- Select preset set and/or custom checkpoint list
- Optional sample image (default: LibreYOLO `SAMPLE_IMAGE` or bundled sample)
- Table columns: model, load ok/fail, load ms, infer ms, detections, error message
- One model failure does not stop the rest

### Live

- Input: uploaded video file **or** browser webcam
- One active model at a time
- Show annotated stream + FPS + inference ms + detection count
- Drop to latest frame when the client/server falls behind (backpressure)
- Switching models requires stop → change → start

## Model presets

Default presets cover Core detection families. The UI preselects a CPU-friendly starter: `LibreYOLO9t.pt`.

Initial preset checkpoints (exact ids may track LibreYOLO naming):

- `LibreYOLO9t.pt`, `LibreYOLO9s.pt`
- `LibreRFDETRn.pt` (may require `libreyolo[rfdetr]`)
- `LibreDFINEn.pt`, `LibreDEIMn.pt`
- `LibreEdgeCrafters.pt`, `LibreRTDETRr18.pt`
- `LibreNASS.pt`, `LibreYOLOXn.pt`, `LibreYOLO7b.pt`
- `LibreRTMDett.pt`, `LibrePicoDets.pt`

UI also accepts arbitrary checkpoint strings. Weights download on first use via LibreYOLO and stay in the local cache. Unknown or mistyped names fail per-model with a clear error.

## API

All mutating HTTP endpoints use `multipart/form-data` when an image or video file is included. JSON bodies are used only when no file is attached (e.g. smoke with the built-in sample).

### `GET /api/models`

Returns `{ presets: { id, label, family, default?: boolean }[], device }`.

### `POST /api/compare`

Multipart fields:

- `image` (file)
- `models` (JSON string array)
- `conf` (float, default 0.25), optional `iou`, optional `imgsz`

Response: `{ results: PerModelCompare[] }` where each item has:

- `model`, `inference_ms`
- `annotated_jpeg_base64` (null on failure)
- `detections: { label, conf, xyxy: [x1,y1,x2,y2] }[]`
- `error` (null on success)

### `POST /api/smoke`

JSON or multipart:

- `models: string[]`
- optional `image` file; if omitted, use LibreYOLO `SAMPLE_IMAGE`

Response: `{ results: PerModelSmoke[] }` with:

- `model`, `load_ok`, `load_ms`, `infer_ok`, `infer_ms`, `num_detections`, `error`

### Live upload + WebSocket

1. Optional `POST /api/live/upload` with video file → `{ upload_id }`
2. `WS /api/live`

Client messages:

- `start`: `{ model, conf, source: "camera" | "video", upload_id?: string }`
- binary JPEG frames when `source === "camera"` (browser captures webcam)
- when `source === "video"`, server reads frames from `upload_id` and drives the pace
- `stop`

Server messages (per processed frame):

- `{ jpeg_base64, inference_ms, fps, num_detections, detections, error? }`

Concurrency: one live session at a time for v1. A second `start` while busy returns an error on that socket.

## Error handling

| Case | Behavior |
|---|---|
| Missing / failed download | Fail that model only; continue siblings |
| OOM / load crash | Evict from cache; surface error string |
| Live lag | Prefer newest frame; expose low FPS / high ms |
| Zero detections | Success with count 0 |
| Bad video / camera denied | Fail at start with clear message |

## Security (minimal)

- Reject state-changing HTTP requests whose `Sec-Fetch-Site` is present and not `same-origin` or `none`
- Do not invent app-local auth; published private/team apps rely on Cursor sign-in
- Relative API URLs only (no hard-coded localhost origins)

## Stack and repo layout

```
backend/          FastAPI app, model cache, LibreYOLO integration
frontend/         Vite + React + TypeScript + Tailwind
docs/superpowers/specs/   this design
README.md         what it is + how to run locally
```

Dev servers bind an uncommon host port; backend and frontend use relative `/api` via Vite proxy in development.

## Out of scope (v1)

- Dataset `val()` / mAP comparison
- Multi-model simultaneous live
- Training, export, tracking
- Auth, database, persistent run history
- GPU as a hard requirement (CPU must work; slowness is a valid result)

## Implementation notes

- Prefer official LibreYOLO factory: `LibreYOLO("LibreYOLO9t.pt")`
- Annotated images: draw boxes server-side (Pillow/OpenCV) so the UI stays dumb
- Model cache keyed by checkpoint string; unload policy can be LRU if memory pressure appears
- RF-DETR may need `libreyolo[rfdetr]`; smoke/compare should report install/import errors cleanly if missing
