# LibreYOLO Model Verifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a FastAPI + Vite SPA that verifies LibreYOLO detection models via image compare, smoke runs, and live video/webcam streaming.

**Architecture:** Python FastAPI owns LibreYOLO load/cache, annotation, compare/smoke HTTP APIs, and a single live WebSocket session. A Vite React TypeScript SPA provides Compare / Smoke / Live tabs and talks to the backend over relative `/api` (Vite proxy in dev).

**Tech Stack:** Python 3.11+, FastAPI, Uvicorn, LibreYOLO, Pillow/OpenCV, pytest; Vite, React 19, TypeScript, Tailwind CSS.

## Global Constraints

- No Next.js (SEO/SSR not required)
- No dataset `val()` / mAP in v1
- One live session at a time
- CPU must work; slowness is a valid result
- Reject mutating HTTP when `Sec-Fetch-Site` is present and not `same-origin` or `none`
- Relative API URLs only (no hard-coded localhost origins)
- Do not invent app-local auth
- Develop and push on branch `main`
- Do not open a pull request unless the user asks

## File structure

```
backend/
  pyproject.toml                 # deps: fastapi, uvicorn, libreyolo, pillow, opencv-python-headless, pytest, httpx
  app/
    __init__.py
    main.py                      # FastAPI app, middleware, routers, static mount optional
    security.py                  # Sec-Fetch-Site guard
    presets.py                   # Core checkpoint list
    types.py                     # Pydantic response models
    annotate.py                  # boxes → JPEG bytes
    model_cache.py               # load/cache LibreYOLO instances
    inference.py                 # predict + timing helpers
    live_session.py              # single-session live state
    routers/
      models.py                  # GET /api/models
      compare.py                 # POST /api/compare
      smoke.py                   # POST /api/smoke
      live.py                    # POST /api/live/upload + WS /api/live
  tests/
    test_security.py
    test_annotate.py
    test_compare.py
    test_smoke.py
    test_live.py
    conftest.py                  # fake LibreYOLO fixtures
frontend/
  package.json
  vite.config.ts                 # proxy /api → backend
  index.html
  src/
    main.tsx
    App.tsx                      # tab shell
    index.css                    # Tailwind + CSS variables
    api.ts                       # fetch + WebSocket helpers
    types.ts
    components/
      ModelPicker.tsx
      MetricsBar.tsx
      DetectionTable.tsx
    pages/
      ComparePage.tsx
      SmokePage.tsx
      LivePage.tsx
README.md
```

---

### Task 1: Backend scaffold, security, annotate, presets

**Files:**
- Create: `backend/pyproject.toml`
- Create: `backend/app/__init__.py`
- Create: `backend/app/main.py`
- Create: `backend/app/security.py`
- Create: `backend/app/presets.py`
- Create: `backend/app/types.py`
- Create: `backend/app/annotate.py`
- Create: `backend/tests/conftest.py`
- Create: `backend/tests/test_security.py`
- Create: `backend/tests/test_annotate.py`
- Create: `README.md` (stub with project name; expand in Task 5)

**Interfaces:**
- Produces: `require_same_origin(request: Request) -> None` raises `HTTPException(403)` when `Sec-Fetch-Site` present and not in `{"same-origin","none"}`
- Produces: `PRESETS: list[Preset]` with fields `id`, `label`, `family`, `default: bool`
- Produces: `annotate_image(image_rgb: np.ndarray, detections: list[Detection], names ignored) -> bytes` JPEG
- Produces: Pydantic models `Detection`, `CompareResult`, `SmokeResult`, `ModelsResponse`

- [ ] **Step 1: Write failing security + annotate tests**

```python
# backend/tests/test_security.py
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.app.security import install_sec_fetch_guard

def build_app():
    app = FastAPI()
    install_sec_fetch_guard(app)

    @app.post("/api/x")
    def x():
        return {"ok": True}

    return app

def test_allows_missing_sec_fetch_site():
    client = TestClient(build_app())
    assert client.post("/api/x").status_code == 200

def test_allows_same_origin():
    client = TestClient(build_app())
    assert client.post("/api/x", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200

def test_rejects_cross_site():
    client = TestClient(build_app())
    assert client.post("/api/x", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
```

```python
# backend/tests/test_annotate.py
import numpy as np
from backend.app.annotate import annotate_image
from backend.app.types import Detection

def test_annotate_returns_jpeg_bytes():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    dets = [Detection(label="person", conf=0.9, xyxy=[10, 10, 40, 40])]
    out = annotate_image(img, dets)
    assert out[:2] == b"\xff\xd8"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd backend && python -m pytest tests/test_security.py tests/test_annotate.py -v`  
Expected: FAIL (import / module not found)

- [ ] **Step 3: Implement scaffold + code**

`backend/pyproject.toml`:

```toml
[project]
name = "libreyolo-verifier"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "fastapi>=0.115",
  "uvicorn[standard]>=0.32",
  "python-multipart>=0.0.12",
  "libreyolo",
  "pillow>=10",
  "opencv-python-headless>=4.10",
  "numpy>=1.26",
]

[project.optional-dependencies]
dev = ["pytest>=8", "httpx>=0.27"]

[tool.pytest.ini_options]
pythonpath = [".."]
testpaths = ["tests"]
```

`backend/app/presets.py` — include at least:

```python
PRESETS = [
  {"id": "LibreYOLO9t.pt", "label": "YOLOv9-t", "family": "YOLOv9", "default": True},
  {"id": "LibreYOLO9s.pt", "label": "YOLOv9-s", "family": "YOLOv9", "default": False},
  {"id": "LibreRFDETRn.pt", "label": "RF-DETR-n", "family": "RF-DETR", "default": False},
  {"id": "LibreDFINEn.pt", "label": "D-FINE-n", "family": "D-FINE", "default": False},
  {"id": "LibreDEIMn.pt", "label": "DEIM-n", "family": "DEIM", "default": False},
  {"id": "LibreECs.pt", "label": "EdgeCrafter-s", "family": "EdgeCrafter", "default": False},
  {"id": "LibreRTDETRr18.pt", "label": "RT-DETR-r18", "family": "RT-DETR", "default": False},
  {"id": "LibreYOLONASs.pt", "label": "YOLO-NAS-s", "family": "YOLO-NAS", "default": False},
  {"id": "LibreYOLOXn.pt", "label": "YOLOX-n", "family": "YOLOX", "default": False},
  {"id": "LibreYOLO7b.pt", "label": "YOLOv7-b", "family": "YOLOv7", "default": False},
  {"id": "LibreRTMDett.pt", "label": "RTMDet-t", "family": "RTMDet", "default": False},
  {"id": "LibrePICODETs.pt", "label": "PicoDet-s", "family": "PicoDet", "default": False},
]
```

`security.py`: middleware that only checks mutating methods (`POST`, `PUT`, `PATCH`, `DELETE`).

`annotate.py`: draw rectangles + label text with Pillow or OpenCV; encode JPEG quality 85; input is RGB `uint8`.

`main.py`: create FastAPI `title="LibreYOLO Verifier"`, install guard, include empty routers placeholders or skip until Task 2.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd backend && pip install -e ".[dev]" && python -m pytest tests/test_security.py tests/test_annotate.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend README.md
git commit -m "feat: scaffold backend security annotate and presets"
```

---

### Task 2: Model cache, compare API, smoke API

**Files:**
- Create: `backend/app/model_cache.py`
- Create: `backend/app/inference.py`
- Create: `backend/app/routers/models.py`
- Create: `backend/app/routers/compare.py`
- Create: `backend/app/routers/smoke.py`
- Modify: `backend/app/main.py`
- Create: `backend/tests/test_compare.py`
- Create: `backend/tests/test_smoke.py`
- Modify: `backend/tests/conftest.py`

**Interfaces:**
- Consumes: `annotate_image`, `PRESETS`, security middleware
- Produces: `ModelCache.get(checkpoint: str) -> Any` raising on load failure; records load timing via `get_with_timing -> tuple[model, load_ms]`
- Produces: `run_predict(model, image_bgr_or_rgb, conf, iou) -> tuple[list[Detection], infer_ms, annotated_jpeg_bytes]`
- Produces HTTP:
  - `GET /api/models` → `{ presets, device }`
  - `POST /api/compare` multipart `image`, `models` (JSON array string), `conf`, optional `iou`/`imgsz`
  - `POST /api/smoke` JSON `{ models, conf? }` or multipart with optional image

- [ ] **Step 1: Write failing API tests with a fake LibreYOLO**

In `conftest.py`, monkeypatch `backend.app.model_cache.LibreYOLO` (or the import site) with a Fake that:

- `__init__(self, name)` stores name; if name contains `MISSING` raise `RuntimeError("not found")`
- `__call__(self, source, conf=0.25, iou=0.45, **kwargs)` returns object with `.boxes` iterable of simple namespace/`SimpleNamespace(cls=0, conf=0.8, xyxy=[[1,2,3,4]])` and `.names={0:"person"}`

```python
# backend/tests/test_compare.py
from fastapi.testclient import TestClient
from backend.app.main import app
import numpy as np
import io
from PIL import Image

def _png_bytes():
    buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()

def test_compare_returns_per_model_results(monkeypatch_libreyolo):
    client = TestClient(app)
    r = client.post(
        "/api/compare",
        files={"image": ("t.png", _png_bytes(), "image/png")},
        data={"models": '["LibreYOLO9t.pt"]', "conf": "0.25"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["model"] == "LibreYOLO9t.pt"
    assert body["results"][0]["error"] is None
    assert body["results"][0]["annotated_jpeg_base64"]
```

```python
# backend/tests/test_smoke.py
def test_smoke_continues_after_one_failure(monkeypatch_libreyolo):
    client = TestClient(app)
    r = client.post("/api/smoke", json={"models": ["LibreYOLO9t.pt", "MISSING.pt"]})
    assert r.status_code == 200
    by = {x["model"]: x for x in r.json()["results"]}
    assert by["LibreYOLO9t.pt"]["infer_ok"] is True
    assert by["MISSING.pt"]["load_ok"] is False
```

- [ ] **Step 2: Run tests — expect FAIL**

Run: `cd backend && python -m pytest tests/test_compare.py tests/test_smoke.py -v`  
Expected: FAIL (routes missing)

- [ ] **Step 3: Implement cache + routers**

`model_cache.py` sketch:

```python
class ModelCache:
    def __init__(self):
        self._models: dict[str, object] = {}

    def get_with_timing(self, checkpoint: str) -> tuple[object, float]:
        if checkpoint in self._models:
            return self._models[checkpoint], 0.0
        t0 = time.perf_counter()
        model = LibreYOLO(checkpoint)  # import from libreyolo
        ms = (time.perf_counter() - t0) * 1000
        self._models[checkpoint] = model
        return model, ms

    def evict(self, checkpoint: str) -> None:
        self._models.pop(checkpoint, None)
```

`inference.py`: convert uploaded bytes → RGB numpy; call `model(image, conf=..., iou=...)`; extract detections; annotate; return timings. Catch all exceptions into error strings for per-model results — never abort the whole batch.

Wire routers into `main.py`. Store a process-global `ModelCache` on `app.state.cache`.

- [ ] **Step 4: Run tests — expect PASS**

Run: `cd backend && python -m pytest tests/ -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend
git commit -m "feat: add compare and smoke APIs with model cache"
```

---

### Task 3: Live upload + WebSocket session

**Files:**
- Create: `backend/app/live_session.py`
- Create: `backend/app/routers/live.py`
- Modify: `backend/app/main.py`
- Create: `backend/tests/test_live.py`
- Create: `backend/data/.gitkeep` (temp uploads under `backend/data/uploads/`, gitignored)

**Interfaces:**
- Consumes: `ModelCache`, `run_predict` / frame annotate helpers
- Produces:
  - `POST /api/live/upload` → `{ upload_id: str }`
  - `WS /api/live` message protocol from the design spec
- Produces: `LiveSessionManager` with `busy: bool`, `start(...)`, `stop()`, rejecting second concurrent start

- [ ] **Step 1: Write failing live tests**

```python
# backend/tests/test_live.py
from fastapi.testclient import TestClient
from backend.app.main import app

def test_live_upload_returns_id(tmp_path, monkeypatch):
    client = TestClient(app)
    r = client.post(
        "/api/live/upload",
        files={"video": ("a.mp4", b"not-a-real-mp4", "video/mp4")},
    )
    # Accept 200 with id even if later decode fails at start — or 400 for invalid.
    # Prefer: store bytes and validate on start.
    assert r.status_code == 200
    assert "upload_id" in r.json()

def test_second_live_start_rejected(monkeypatch_libreyolo):
    client = TestClient(app)
    with client.websocket_connect("/api/live") as ws1:
        ws1.send_json({"type": "start", "model": "LibreYOLO9t.pt", "conf": 0.25, "source": "camera"})
        # send one tiny jpeg frame...
        # then second socket start should error
        with client.websocket_connect("/api/live") as ws2:
            ws2.send_json({"type": "start", "model": "LibreYOLO9t.pt", "conf": 0.25, "source": "camera"})
            msg = ws2.receive_json()
            assert msg.get("error")
```

For camera mode tests: build a minimal JPEG with Pillow and `ws.send_bytes(jpeg)`.

For video mode: either skip heavy OpenCV decode in unit tests by monkeypatching a frame generator, or use a tiny synthetic mp4 fixture if easy; prefer monkeypatch `cv2.VideoCapture` to yield 2 fake frames then end.

- [ ] **Step 2: Run — expect FAIL**

Run: `cd backend && python -m pytest tests/test_live.py -v`

- [ ] **Step 3: Implement live session**

Behavior:

- Global lock / flag for one active session
- `source=camera`: wait for binary frames; process newest only (keep a single-slot latest-frame buffer)
- `source=video`: open upload path with OpenCV; loop frames; sleep based on video FPS if available; stop at EOF or `stop` message
- Each reply JSON: `jpeg_base64`, `inference_ms`, `fps`, `num_detections`, `detections`, `error` optional
- On process exception: send error, clear busy

Upload storage: `backend/data/uploads/{uuid}.mp4` with cleanup on stop/startup optional.

- [ ] **Step 4: Run all backend tests — expect PASS**

Run: `cd backend && python -m pytest tests/ -v`

- [ ] **Step 5: Commit**

```bash
git add backend
git commit -m "feat: add live upload and websocket inference"
```

---

### Task 4: Frontend scaffold + Compare + Smoke pages

**Files:**
- Create: `frontend/package.json`, `vite.config.ts`, `tsconfig.json`, `tsconfig.app.json`, `index.html`, `tailwind` config / `@tailwindcss/vite`
- Create: `frontend/src/main.tsx`, `App.tsx`, `index.css`, `api.ts`, `types.ts`
- Create: `frontend/src/components/ModelPicker.tsx`, `DetectionTable.tsx`, `MetricsBar.tsx`
- Create: `frontend/src/pages/ComparePage.tsx`, `SmokePage.tsx`

**Interfaces:**
- Consumes: `GET /api/models`, `POST /api/compare`, `POST /api/smoke`
- Produces: tabbed UI shell with Compare + Smoke working end-to-end against backend

- [ ] **Step 1: Scaffold Vite React TS app**

```bash
cd /agent/repos/tmp-ea5e9de17c7c88fa
npm create vite@latest frontend -- --template react-ts
cd frontend && npm install && npm install -D tailwindcss @tailwindcss/vite
```

`vite.config.ts` proxy:

```ts
server: {
  host: "127.0.0.1",
  port: 5177,
  proxy: {
    "/api": { target: "http://127.0.0.1:8765", changeOrigin: true, ws: true },
  },
},
```

Visual direction (not purple/cream/broadsheet): dark slate industrial lab feel — CSS variables `--bg`, `--panel`, `--accent` (teal), `--text`; expressive font via Google Fonts e.g. `"IBM Plex Sans"` + `"IBM Plex Mono"` for metrics. Brand **LibreYOLO Verifier** as hero-level title on the shell.

- [ ] **Step 2: Implement API client + ModelPicker**

`api.ts`:

```ts
export async function fetchModels() {
  const r = await fetch("/api/models");
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function compare(image: File, models: string[], conf: number) {
  const fd = new FormData();
  fd.append("image", image);
  fd.append("models", JSON.stringify(models));
  fd.append("conf", String(conf));
  const r = await fetch("/api/compare", { method: "POST", body: fd });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
```

`ModelPicker`: checklist of presets + text input to add custom checkpoint ids; expose `selected: string[]`.

- [ ] **Step 3: ComparePage + SmokePage**

ComparePage states: empty / loading / error / results grid.  
SmokePage: run button → table with load/infer columns; show row errors in red text.

Cover empty, loading, and error UI copy in Japanese or bilingual short English — pick **Japanese UI labels** to match the user.

- [ ] **Step 4: Manually typecheck**

Run: `cd frontend && npm run build`  
Expected: success

- [ ] **Step 5: Commit**

```bash
git add frontend
git commit -m "feat: add verifier UI shell with compare and smoke"
```

---

### Task 5: Live page, README, root run scripts, end-to-end check

**Files:**
- Create: `frontend/src/pages/LivePage.tsx`
- Modify: `frontend/src/App.tsx` (add Live tab)
- Modify: `frontend/src/api.ts` (WebSocket helpers)
- Modify: `README.md`
- Create: `scripts/dev.sh` (optional) starting uvicorn `:8765` + vite `:5177`
- Create: `.gitignore` (node_modules, weights, uploads, __pycache__, dist)

**Interfaces:**
- Consumes: `POST /api/live/upload`, `WS /api/live`
- LivePage: choose camera or video file; start/stop; show annotated frames + MetricsBar

- [ ] **Step 1: Implement LivePage**

Camera path:

1. `getUserMedia`
2. open `WebSocket` to `ws://${location.host}/api/live` (via Vite proxy) — use `const proto = location.protocol === "https:" ? "wss" : "ws"; const ws = new WebSocket(`${proto}://${location.host}/api/live`)`
3. send start JSON
4. draw video to canvas on interval (~10–15 FPS send); `canvas.toBlob` jpeg → `ws.send(blob)`
5. on message, set `<img src={`data:image/jpeg;base64,${jpeg_base64}`}>` and update metrics
6. keep only latest in-flight send (skip if previous blob not finished)

Video path:

1. `POST /api/live/upload`
2. WS start with `source:"video", upload_id`
3. render server frames the same way

- [ ] **Step 2: README**

Include:

- What the app does (Compare / Smoke / Live)
- Backend: `cd backend && pip install -e ".[dev]" && uvicorn app.main:app --host 127.0.0.1 --port 8765`
- Frontend: `cd frontend && npm install && npm run dev -- --host 127.0.0.1 --port 5177`
- Note: first model download can take time; CPU inference may be slow
- Note: RF-DETR may need `pip install "libreyolo[rfdetr]"`

- [ ] **Step 3: Run backend tests + frontend build**

```bash
cd backend && python -m pytest tests/ -v
cd ../frontend && npm run build
```

Expected: all green

- [ ] **Step 4: Smoke the real stack with LibreYOLO9t on SAMPLE path if environment allows**

Start both servers; hit `GET /api/models`; optional one compare with a tiny PNG. If GPU/CPU download is too heavy for CI here, keep fake tests as gate and document real run in README.

- [ ] **Step 5: Commit + push**

```bash
git add -A
git commit -m "feat: add live verification UI and run docs"
git push -u origin main
```

---

## Spec coverage checklist

| Spec item | Task |
|---|---|
| Compare multi-model image | Task 2 + 4 |
| Smoke table load/infer | Task 2 + 4 |
| Live video + webcam | Task 3 + 5 |
| Presets + custom checkpoint | Task 1 + 4 |
| Sec-Fetch-Site guard | Task 1 |
| One live session | Task 3 |
| Per-model error isolation | Task 2 |
| FastAPI + Vite (no Next) | Tasks 1–5 |
| README local run | Task 5 |
| No mAP / auth / DB | respected (omitted) |

## Plan self-review notes

- Checkpoint ids corrected to published LibreYOLO names (`LibreECs.pt`, `LibreYOLONASs.pt`, `LibrePICODETs.pt`)
- Live video uses upload_id then server-driven frames; camera uses client JPEG binaries
- Tests mock LibreYOLO so the suite does not require multi-GB downloads
