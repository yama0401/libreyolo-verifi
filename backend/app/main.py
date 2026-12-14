from fastapi import FastAPI

from backend.app.model_cache import ModelCache
from backend.app.live_session import LiveSessionManager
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