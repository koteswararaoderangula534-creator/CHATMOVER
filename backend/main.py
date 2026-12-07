"""FastAPI entry point for the ChatMover backend."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router as api_router
from backend.config.settings import settings
from backend.core.orchestrator import (
    initialize_memory,
    shutdown_audio_sessions,
    start_wake_word_listener,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite memory and start offline wake-word standby on boot."""
    await initialize_memory()
    await start_wake_word_listener()
    try:
        yield
    finally:
        await shutdown_audio_sessions()


app = FastAPI(
    title=settings.app_name,
    description="ChatMover — Your Personal AI Companion (Wi-Fi AI robot backend).",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(api_router)

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the ChatMover web interface at http://127.0.0.1:8000/."""
    return FileResponse(FRONTEND_DIR / "index.html")


logger.info("Initialized %s in %s mode", settings.app_name, settings.app_env)
