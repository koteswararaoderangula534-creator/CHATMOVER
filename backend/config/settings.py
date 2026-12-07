"""Application settings loaded from environment variables (.env)."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root (ROBOT/) and load .env if it exists
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE)


@dataclass(frozen=True)
class Settings:
    """Central configuration values for the ChatMover backend."""

    app_name: str = os.getenv("APP_NAME", "ChatMover")
    app_env: str = os.getenv("APP_ENV", "development")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Online AI (Google Gemini API)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # Text-to-Speech (edge-tts voices for English and Telugu)
    tts_voice_en: str = os.getenv("TTS_VOICE_EN", "en-IN-NeerjaNeural")
    tts_voice_te: str = os.getenv("TTS_VOICE_TE", "te-IN-ShrutiNeural")

    # Offline Wake Word (Vosk)
    wake_word_phrase: str = os.getenv("WAKE_WORD_PHRASE", "ChatMover")
    vosk_model_path: str = os.getenv(
        "VOSK_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "vosk-model-small-en-us-0.15"),
    )

    # Persistent Conversation Memory (SQLite)
    database_path: str = os.getenv(
        "DATABASE_PATH",
        str(PROJECT_ROOT / "data" / "companion_memory.db"),
    )


settings = Settings()
