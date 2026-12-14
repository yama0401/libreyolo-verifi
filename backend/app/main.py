from fastapi import FastAPI

from backend.app.model_cache import ModelCache
from backend.app.routers import compare, models, smoke
from backend.app.security import install_sec_fetch_guard

app = FastAPI(title="LibreYOLO Verifier")
app.state.cache = ModelCache()
install_sec_fetch_guard(app)

app.include_router(models.router)
app.include_router(compare.router)
app.include_router(smoke.router)