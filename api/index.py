"""Vercel serverless entrypoint exposing the ChatMover FastAPI application."""

from backend.main import app

__all__ = ["app"]
