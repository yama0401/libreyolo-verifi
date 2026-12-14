from fastapi import FastAPI

from backend.app.security import install_sec_fetch_guard

app = FastAPI(title="LibreYOLO Verifier")
install_sec_fetch_guard(app)