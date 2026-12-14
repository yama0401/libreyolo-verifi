from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.live_session import LiveSessionManager
from backend.app.model_cache import ModelCache
from backend.app.routers import compare, live, models, smoke
from backend.app.security import install_sec_fetch_guard

app = FastAPI(title="LibreYOLO Verifier")
app.state.cache = ModelCache()
app.state.live_manager = LiveSessionManager()
install_sec_fetch_guard(app)

app.include_router(models.router)
app.include_router(compare.router)
app.include_router(smoke.router)
app.include_router(live.router)

_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    _assets = _FRONTEND_DIST / "assets"
    if _assets.is_dir():
        app.mount("/assets", StaticFiles(directory=_assets), name="assets")

    @app.get("/")
    async def spa_index() -> FileResponse:
        return FileResponse(_frontend_index())

    @app.get("/{spa_path:path}")
    async def spa_fallback(spa_path: str) -> FileResponse:
        # API routes are registered above; this only catches unmatched GETs.
        candidate = (_FRONTEND_DIST / spa_path).resolve()
        if (
            spa_path
            and candidate.is_file()
            and candidate.is_relative_to(_FRONTEND_DIST.resolve())
        ):
            return FileResponse(candidate)
        return FileResponse(_frontend_index())


def _frontend_index() -> Path:
    return _FRONTEND_DIST / "index.html"