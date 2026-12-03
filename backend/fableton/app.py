"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from fableton.auth import ensure_token, token_middleware
from fableton.config import Settings
from fableton.context import build_context
from fableton.live.client import LiveClient

if TYPE_CHECKING:
    from fableton.engine.client import Engine


def create_app(settings: Settings, live_client: LiveClient | None = None, start_worker: bool = True, engine: Engine | None = None) -> FastAPI:
    """Create the app: token middleware, routers, static front end.

    Args:
        settings: Runtime settings.
        live_client: Injected Live client (tests pass a fake), handed to the Live backend; default connects per settings.
        start_worker: Whether to start the background job worker.
        engine: Injected audio engine (tests pass an in-process one), handed to the engine backend; default opens the sound card per settings.
    """
    token = ensure_token(settings.data_dir)
    ctx = build_context(settings, live_client=live_client, start_worker=start_worker, engine=engine)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_worker:
            ctx.backend.start()
        observer = ctx.start_library_watch() if start_worker else None
        yield
        if observer is not None:
            observer.stop()
        if ctx.worker:
            ctx.worker.stop()
        try:
            ctx.backend.close()
        finally:  # whatever became of the backend, the database connections are not left open
            ctx.connections.close()

    app = FastAPI(title="Fableton", lifespan=lifespan)
    app.state.settings = settings
    app.state.ctx = ctx

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {"reason": str(exc.detail)}
        return JSONResponse(detail, status_code=exc.status_code)

    from fableton import ws
    from fableton.api import control, decks, library

    app.include_router(control.router)
    app.include_router(library.router)
    app.include_router(decks.router)
    app.include_router(ws.router)

    @app.middleware("http")
    async def _auth(request: Request, call_next):
        return await token_middleware(request, call_next, token)

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True, "backend": ctx.backend.name}

    if settings.frontend_dist is not None:
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
    return app


def app() -> FastAPI:
    """Uvicorn factory entry point: `uvicorn fableton.app:app --factory`."""
    from fableton.config import load_settings

    return create_app(load_settings())
