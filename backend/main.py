"""FastAPI entry point for the ChatMover backend."""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import AsyncIterator

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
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
    """Initialize SQLite memory and start offline wake-word standby on local boot."""
    try:
        await initialize_memory()
    except Exception as exc:
        logger.error("Memory initialization failed during startup (%s: %s)", type(exc).__name__, exc)
    if not settings.cloud_mode:
        await start_wake_word_listener()
    try:
        yield
    finally:
        await shutdown_audio_sessions()


app = FastAPI(
    title=settings.app_name,
    description="ChatMover — Your Personal AI Companion (Web & Wi-Fi AI backend).",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the ChatMover web interface at http://127.0.0.1:8000/."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.is_file():
        return JSONResponse(
            status_code=500,
            content={"detail": "Frontend entry file is missing from deployment bundle."},
        )
    return FileResponse(index_file)


logger.info("Initialized %s in %s mode", settings.app_name, settings.app_env)
