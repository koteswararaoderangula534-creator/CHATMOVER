"""Vercel serverless entrypoint exposing the ChatMover FastAPI application."""

from pathlib import Path
import sys

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.main import app  # noqa: E402

__all__ = ["app"]
