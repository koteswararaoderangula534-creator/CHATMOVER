"""Speech-to-Text (STT) voice recognition service with continuous VAD.

Continuously monitors the default Windows microphone using sounddevice,
detects when the user starts and finishes speaking via adaptive RMS voice
activity detection (no fixed recording timer), saves the completed utterance
to a temporary 16 kHz mono WAV file, and transcribes it using Gemini.
"""

from array import array
import asyncio
from collections import deque
import math
from pathlib import Path
import tempfile
import threading
from typing import Any
import wave

from google import genai
from google.genai import types
try:
    import sounddevice as sd
except Exception:  # pragma: no cover - cloud environments without PortAudio
    sd = None  # type: ignore[assignment]

from backend.config.settings import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

SAMPLE_RATE: int = 16000
CHANNELS: int = 1
SAMPLE_WIDTH_BYTES: int = 2  # 16-bit signed PCM

# 30 ms frames give responsive VAD and <= 30 ms Stop-button reaction time.
FRAME_DURATION_MS: int = 30
FRAME_SAMPLES: int = (SAMPLE_RATE * FRAME_DURATION_MS) // 1000  # 480 frames

FLUSH_FRAMES: int = 4              # ~120 ms initial OS driver flush
CALIBRATION_FRAMES: int = 8        # ~240 ms ambient noise floor seed
PRE_SPEECH_FRAMES: int = 15        # ~450 ms pre-roll so word beginnings aren't clipped
MIN_SPEECH_STREAK: int = 3         # ~90 ms sustained voice to start utterance
SILENCE_TIMEOUT_SECONDS: float = 1.4
MIN_ACTIVE_SPEECH_SECONDS: float = 0.24
MAX_UTTERANCE_SECONDS: float = 90.0

MIN_SPEECH_RMS: float = 280.0
SPEECH_MULTIPLIER: float = 2.5
SILENCE_MULTIPLIER: float = 1.7

_TRANSCRIPTION_PROMPT: str = (
    "Transcribe the exact spoken words from this audio recording accurately in any language. "
    "The speaker may speak Telugu, English, Hindi, Tamil, Kannada, Malayalam, Marathi, Bengali, "
    "Gujarati, Punjabi, Urdu, Odia, or other international languages, as well as natural code-switched "
    "speech such as Tenglish (Telugu+English), Hinglish (Hindi+English), or Tanglish (Tamil+English). "
    "Automatically detect the language(s) spoken and write each regional language in its standard native script "
    "(for example Telugu in Telugu script, Hindi and Marathi in Devanagari, Tamil in Tamil script, Kannada in Kannada script, "
    "Malayalam in Malayalam script, Bengali in Bengali script, Gujarati in Gujarati script, Punjabi in Gurmukhi, "
    "Urdu in Urdu script, Odia in Odia script). "
    "Keep English words, technical terms (such as Python, AI, ML, neural networks, programming, algorithms, loops, ESP32), "
    "and short English stop commands like 'no' in English script. "
    "Do not transliterate English technical words into Indic scripts. "
    "Do not translate the speech into English or another language. "
    "Do not summarize, correct grammar, or rewrite what the user said. "
    "Return only the spoken words without explanations, labels, or extra text. "
    "If no speech is audible or only background noise is present, return an empty response."
)


def _sanitize_error(error: Exception) -> str:
    """Format an exception message without ever revealing the API key."""
    message = str(error)
    if settings.gemini_api_key:
        message = message.replace(settings.gemini_api_key, "[REDACTED]")
    return f"{type(error).__name__}: {message}"


def _compute_rms(pcm_bytes: bytes) -> float:
    """Compute RMS energy of 16-bit signed PCM audio using Python's stdlib array."""
    samples = array("h")
    samples.frombytes(pcm_bytes)
    if not samples:
        return 0.0
    energy = sum(sample * sample for sample in samples)
    return math.sqrt(energy / len(samples))


def _write_wav_chunks(temp_path: str, chunks: list[bytes]) -> None:
    """Write collected PCM chunks to a 16 kHz mono WAV file."""
    with wave.open(temp_path, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(b"".join(chunks))


def _record_utterance_vad(
    temp_path: str,
    stop_event: threading.Event | None = None,
) -> tuple[bool, bool, str]:
    """Continuously capture microphone audio until speech completes or stop_event fires.

    Returns (captured_speech, cancelled, status_message).
    """
    pre_buffer: deque[bytes] = deque(maxlen=PRE_SPEECH_FRAMES)
    utterance_chunks: list[bytes] = []

    silence_limit_frames = max(1, int((SILENCE_TIMEOUT_SECONDS * 1000) / FRAME_DURATION_MS))
    min_active_frames = max(1, int((MIN_ACTIVE_SPEECH_SECONDS * 1000) / FRAME_DURATION_MS))
    max_utterance_frames = max(1, int((MAX_UTTERANCE_SECONDS * 1000) / FRAME_DURATION_MS))

    noise_samples: list[float] = []
    noise_rms = 120.0
    speech_started = False
    speech_streak = 0
    silence_frames = 0
    active_speech_frames = 0

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=FRAME_SAMPLES,
    ) as stream:
        # Flush initial driver buffer frames before listening.
        for _ in range(FLUSH_FRAMES):
            if stop_event and stop_event.is_set():
                return False, True, "Listening stopped."
            stream.read(FRAME_SAMPLES)

        while True:
            if stop_event and stop_event.is_set():
                return False, True, "Listening stopped."

            raw_data, overflowed = stream.read(FRAME_SAMPLES)
            if overflowed:
                logger.warning("Microphone input buffer overflowed during listening.")

            if stop_event and stop_event.is_set():
                return False, True, "Listening stopped."

            chunk = bytes(raw_data)
            frame_rms = _compute_rms(chunk)

            # Seed ambient noise estimate during the first few quiet frames.
            if not speech_started and len(noise_samples) < CALIBRATION_FRAMES:
                noise_samples.append(min(frame_rms, 500.0))
                noise_rms = sum(noise_samples) / len(noise_samples)
                pre_buffer.append(chunk)
                continue

            speech_threshold = max(MIN_SPEECH_RMS, noise_rms * SPEECH_MULTIPLIER)
            silence_threshold = max(MIN_SPEECH_RMS * 0.72, noise_rms * SILENCE_MULTIPLIER)

            if not speech_started:
                pre_buffer.append(chunk)
                if frame_rms >= speech_threshold:
                    speech_streak += 1
                    if speech_streak >= MIN_SPEECH_STREAK:
                        speech_started = True
                        utterance_chunks.extend(pre_buffer)
                        active_speech_frames = speech_streak
                        silence_frames = 0
                        logger.info("Speech detected; capturing utterance...")
                else:
                    speech_streak = 0
                    # Slowly adapt noise floor when the room is quiet.
                    noise_rms = 0.94 * noise_rms + 0.06 * min(frame_rms, 500.0)
            else:
                utterance_chunks.append(chunk)
                if frame_rms >= silence_threshold:
                    active_speech_frames += 1
                    silence_frames = 0
                else:
                    silence_frames += 1

                if silence_frames >= silence_limit_frames:
                    logger.info("End of speech detected after silence.")
                    break
                if len(utterance_chunks) >= max_utterance_frames:
                    logger.info("Reached maximum single-utterance buffer limit.")
                    break

    if active_speech_frames < min_active_frames or not utterance_chunks:
        return False, False, "Ignored brief background noise."

    _write_wav_chunks(temp_path, utterance_chunks)
    return True, False, "Utterance captured."


_stt_client_lock = threading.Lock()
_cached_stt_client: genai.Client | None = None
_cached_stt_key: str = ""


def _get_stt_client() -> genai.Client:
    """Reuse a single genai.Client instance for faster STT requests."""
    global _cached_stt_client, _cached_stt_key
    api_key = settings.gemini_api_key.strip()
    with _stt_client_lock:
        if _cached_stt_client is None or _cached_stt_key != api_key:
            _cached_stt_client = genai.Client(api_key=api_key)
            _cached_stt_key = api_key
        return _cached_stt_client


def _transcribe_audio_bytes_sync(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """Send raw audio bytes to Gemini for multilingual speech transcription."""
    client = _get_stt_client()
    clean_mime = (mime_type or "audio/webm").split(";")[0].strip().lower() or "audio/webm"
    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime)

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=[_TRANSCRIPTION_PROMPT, audio_part],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (getattr(response, "text", None) or "").strip()


def _transcribe_wav_file(temp_path: str) -> str:
    """Read WAV bytes and send them to Gemini for transcription."""
    wav_bytes = Path(temp_path).read_bytes()
    return _transcribe_audio_bytes_sync(wav_bytes, mime_type="audio/wav")


async def transcribe_audio_bytes(
    audio_bytes: bytes,
    mime_type: str = "audio/webm",
) -> dict[str, Any]:
    """Transcribe browser-recorded audio bytes using Gemini STT."""
    import time

    if not audio_bytes:
        return {
            "success": False,
            "transcription": "",
            "message": "No audio data received.",
        }

    if not settings.gemini_api_key.strip():
        logger.error("Gemini API key is missing in settings.")
        return {
            "success": False,
            "transcription": "",
            "message": "Gemini API key is not configured.",
        }

    started = time.perf_counter()
    try:
        transcription = await asyncio.to_thread(_transcribe_audio_bytes_sync, audio_bytes, mime_type)
        stt_ms = round((time.perf_counter() - started) * 1000.0, 1)
        logger.info("Gemini browser STT completed in %.1f ms", stt_ms)
        if not transcription:
            return {
                "success": False,
                "transcription": "",
                "message": "No clear speech was detected in the recording.",
                "stt_ms": stt_ms,
            }
        return {
            "success": True,
            "transcription": transcription,
            "message": "Audio transcribed successfully.",
            "stt_ms": stt_ms,
        }
    except Exception as exc:
        logger.error("Browser STT failed (%s)", _sanitize_error(exc))
        return {
            "success": False,
            "transcription": "",
            "message": f"Speech-to-text failed ({type(exc).__name__}).",
        }


def _remove_temp_file(temp_path: str | None) -> None:
    """Delete the temporary WAV file safely if it exists."""
    if not temp_path:
        return
    try:
        Path(temp_path).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not delete temporary STT file (%s)", type(exc).__name__)


async def listen_for_utterance(
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Listen continuously with VAD until a complete utterance is spoken or stopped."""
    import time

    if stop_event and stop_event.is_set():
        return {
            "success": False,
            "cancelled": True,
            "transcription": "",
            "message": "Listening stopped.",
        }

    if not settings.gemini_api_key.strip():
        logger.error("Gemini API key is missing in settings.")
        return {
            "success": False,
            "cancelled": False,
            "transcription": "",
            "message": "Gemini API key is not configured.",
        }

    if settings.cloud_mode or sd is None:
        return {
            "success": False,
            "cancelled": False,
            "transcription": "",
            "message": "Server microphone capture is unavailable in cloud mode; use browser mic.",
        }

    temp_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            temp_path = tmp_file.name

        rec_started = time.perf_counter()
        captured, cancelled, status_msg = await asyncio.to_thread(
            _record_utterance_vad,
            temp_path,
            stop_event,
        )
        rec_ms = round((time.perf_counter() - rec_started) * 1000.0, 1)

        if cancelled or (stop_event and stop_event.is_set()):
            return {
                "success": False,
                "cancelled": True,
                "transcription": "",
                "message": "Listening stopped.",
            }

        if not captured:
            return {
                "success": False,
                "cancelled": False,
                "transcription": "",
                "message": status_msg,
            }

        logger.info("Transcribing completed utterance with Gemini (capture=%s ms)...", rec_ms)
        stt_started = time.perf_counter()
        transcription = await asyncio.to_thread(_transcribe_wav_file, temp_path)
        stt_ms = round((time.perf_counter() - stt_started) * 1000.0, 1)
        logger.info("Gemini STT completed in %.1f ms", stt_ms)

        if stop_event and stop_event.is_set():
            return {
                "success": False,
                "cancelled": True,
                "transcription": "",
                "message": "Listening stopped.",
            }

        if not transcription:
            return {
                "success": False,
                "cancelled": False,
                "transcription": "",
                "message": "No clear speech was detected in the utterance.",
            }

        return {
            "success": True,
            "cancelled": False,
            "transcription": transcription,
            "message": "Audio transcribed successfully.",
            "stt_ms": stt_ms,
        }
    except Exception as exc:
        if sd is not None and isinstance(exc, getattr(sd, "PortAudioError", ())):
            logger.error("Microphone error (%s)", _sanitize_error(exc))
            return {
                "success": False,
                "cancelled": False,
                "transcription": "",
                "message": f"Microphone error: {exc}",
            }
        logger.error("Speech-to-text failed (%s)", _sanitize_error(exc))
        return {
            "success": False,
            "cancelled": False,
            "transcription": "",
            "message": f"Speech-to-text failed ({type(exc).__name__}).",
        }
    finally:
        _remove_temp_file(temp_path)


async def listen_and_transcribe(
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper that listens via continuous VAD for one full utterance."""
    return await listen_for_utterance(stop_event=stop_event)
