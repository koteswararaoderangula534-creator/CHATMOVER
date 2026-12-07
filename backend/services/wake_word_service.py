"""Offline wake-word detection service using Vosk.

Listens locally on the default microphone during STANDBY mode and triggers
when the wake phrase ("ChatMover") is spoken—without sending standby audio
to Gemini or any cloud service.
"""

import asyncio
import json
from pathlib import Path
import re
import threading

from typing import Any

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - cloud environments without PortAudio
    sd = None  # type: ignore[assignment]

try:
    from vosk import KaldiRecognizer, Model, SetLogLevel
    # Silence verbose Kaldi/Vosk C++ logs on stdout.
    SetLogLevel(-1)
except Exception:  # pragma: no cover - cloud environments without Vosk
    KaldiRecognizer = None  # type: ignore[assignment]
    Model = None  # type: ignore[assignment]
    SetLogLevel = None  # type: ignore[assignment]

from backend.config.settings import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

SAMPLE_RATE: int = 16000
CHANNELS: int = 1
BLOCK_FRAMES: int = 1600  # 100 ms per chunk for low CPU usage and quick stop response

_cached_model: Any = None
_cached_model_path: str | None = None
_model_lock = threading.Lock()


def _normalize_phrase(text: str) -> str:
    """Normalize text and alias compound 'chatmover' to 'chat mover' for wake comparison."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    collapsed = " ".join(cleaned.split()).strip()
    return re.sub(r"\bchatmover\b", "chat mover", collapsed)


def _build_vosk_grammar_phrase(wake_phrase: str | None = None) -> str:
    """Return a Vosk dictionary-compatible wake phrase ('chatmover' -> 'chat mover')."""
    normalized = _normalize_phrase(wake_phrase or settings.wake_word_phrase)
    return normalized or "chat mover"


def is_wake_word_available() -> bool:
    """Return True if local hardware audio, Vosk, and the offline model exist on disk."""
    if settings.cloud_mode or sd is None or Model is None or KaldiRecognizer is None:
        return False
    model_dir = Path(settings.vosk_model_path)
    return model_dir.is_dir() and any(model_dir.iterdir())


def _get_vosk_model() -> Any:
    """Load and cache the local Vosk acoustic model safely."""
    global _cached_model, _cached_model_path

    if Model is None:
        raise RuntimeError("Vosk is not installed in this environment.")

    target_path = str(Path(settings.vosk_model_path))
    with _model_lock:
        if _cached_model is not None and _cached_model_path == target_path:
            return _cached_model
        if not Path(target_path).is_dir():
            raise FileNotFoundError(f"Offline Vosk model not found at: {target_path}")
        logger.info("Loading offline Vosk wake-word model...")
        _cached_model = Model(target_path)
        _cached_model_path = target_path
        return _cached_model


def matches_wake_phrase(recognized_text: str, wake_phrase: str | None = None) -> bool:
    """Return True when recognized offline speech contains the configured wake phrase."""
    target = _normalize_phrase(wake_phrase or settings.wake_word_phrase)
    spoken = _normalize_phrase(recognized_text)
    if not target or not spoken:
        return False
    return target in spoken


def _extract_vosk_text(raw_json: str, field: str) -> str:
    """Safely parse Vosk JSON output for 'text' or 'partial'."""
    try:
        data = json.loads(raw_json)
        return str(data.get(field) or "").strip()
    except (json.JSONDecodeError, TypeError):
        return ""


def _listen_for_wake_word_sync(
    stop_event: threading.Event,
    wake_phrase: str,
) -> tuple[bool, str]:
    """Block in a worker thread listening locally until wake phrase is heard or stopped.

    Returns (detected, message).
    """
    model = _get_vosk_model()
    target_phrase = _build_vosk_grammar_phrase(wake_phrase)
    grammar_json = json.dumps([target_phrase, "[unk]"])
    recognizer = KaldiRecognizer(model, SAMPLE_RATE, grammar_json)

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=BLOCK_FRAMES,
    ) as stream:
        while not stop_event.is_set():
            raw_data, _ = stream.read(BLOCK_FRAMES)
            if stop_event.is_set():
                return False, "Wake-word listener stopped."

            pcm_bytes = bytes(raw_data)
            # Require finalized AcceptWaveform results to prevent false wake triggers from noise/partials.
            if recognizer.AcceptWaveform(pcm_bytes):
                final_text = _extract_vosk_text(recognizer.Result(), "text")
                if matches_wake_phrase(final_text, target_phrase):
                    recognizer.Reset()
                    return True, f"Detected wake phrase: {target_phrase}"

    return False, "Wake-word listener stopped."


async def wait_for_wake_word(stop_event: threading.Event) -> dict[str, str | bool]:
    """Asynchronously wait for the offline wake phrase while in STANDBY."""
    if stop_event.is_set():
        return {"detected": False, "cancelled": True, "message": "Wake-word listener stopped."}

    if not is_wake_word_available():
        return {
            "detected": False,
            "cancelled": False,
            "message": "Offline Vosk wake-word model is not installed.",
        }

    try:
        detected, message = await asyncio.to_thread(
            _listen_for_wake_word_sync,
            stop_event,
            settings.wake_word_phrase,
        )
        return {
            "detected": detected,
            "cancelled": stop_event.is_set() and not detected,
            "message": message,
        }
    except Exception as exc:
        if sd is not None and isinstance(exc, getattr(sd, "PortAudioError", ())):
            logger.error("Wake-word microphone error (%s)", type(exc).__name__)
            return {"detected": False, "cancelled": False, "message": f"Microphone error: {exc}"}
        logger.error("Wake-word listener failed (%s)", type(exc).__name__)
        return {
            "detected": False,
            "cancelled": False,
            "message": f"Wake-word error ({type(exc).__name__}).",
        }
