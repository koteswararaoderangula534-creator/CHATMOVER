"""Vercel serverless entrypoint exposing the ChatMover FastAPI application."""

import os
from pathlib import Path
import sys
import traceback

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from backend.main import app  # noqa: E402
except Exception as exc:  # pragma: no cover - surfaces exact serverless cold-start error safely
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    _raw_tb = traceback.format_exc()
    _secret = os.getenv("GEMINI_API_KEY", "").strip()
    if _secret:
        _raw_tb = _raw_tb.replace(_secret, "[REDACTED]")
    _err_type = type(exc).__name__
    _err_msg = str(exc).replace(_secret, "[REDACTED]") if _secret else str(exc)

    app = FastAPI(title="ChatMover Boot Error")

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    def _boot_error(full_path: str = "") -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": "boot_failed",
                "type": _err_type,
                "message": _err_msg,
                "traceback": _raw_tb,
            },
        )

__all__ = ["app"]
