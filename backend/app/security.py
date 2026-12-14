from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

_MUTATING = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_ALLOWED_SEC_FETCH_SITE = frozenset({"same-origin", "none"})


def require_same_origin(request: Request) -> None:
    if request.method not in _MUTATING:
        return
    site = request.headers.get("Sec-Fetch-Site")
    if site is not None and site not in _ALLOWED_SEC_FETCH_SITE:
        raise HTTPException(status_code=403, detail="Cross-site request rejected")


def install_sec_fetch_guard(app: FastAPI) -> None:
    @app.middleware("http")
    async def sec_fetch_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        try:
            require_same_origin(request)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        return await call_next(request)