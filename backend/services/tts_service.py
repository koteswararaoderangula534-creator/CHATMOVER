"""Text-to-Speech (TTS) audio generation and pipelined playback service.

Generates natural-sounding speech MP3 files with edge-tts across Telugu,
English, Hindi, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Urdu,
and international female Neural voices, splits long answers into natural spoken
segments, prefetches upcoming segments while speaking, and plays via pygame.mixer.
"""

import asyncio
import io
from pathlib import Path
import re
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any

import edge_tts
try:
    import pygame
except Exception:  # pragma: no cover - cloud environments without pygame-ce/SDL
    pygame = SimpleNamespace(
        mixer=SimpleNamespace(
            get_init=lambda: False,
            init=lambda: None,
            quit=lambda: None,
            music=SimpleNamespace(
                load=lambda *_a, **_kw: None,
                play=lambda *_a, **_kw: None,
                get_busy=lambda: False,
                stop=lambda: None,
                unload=lambda: None,
            ),
        )
    )

from backend.config.settings import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_MAX_SEGMENT_CHARS: int = 220

# Verified female edge-tts voices keyed by ISO 639-1 / BCP-47 language tag.
NATIVE_FEMALE_VOICES: dict[str, str] = {
    "ar": "ar-SA-ZariyahNeural",
    "bn": "bn-IN-TanishaaNeural",
    "bn-bd": "bn-BD-NabanitaNeural",
    "bn-in": "bn-IN-TanishaaNeural",
    "de": "de-DE-TanjaNeural",
    "en": "en-IN-NeerjaNeural",
    "en-gb": "en-GB-SoniaNeural",
    "en-in": "en-IN-NeerjaNeural",
    "en-us": "en-US-AvaMultilingualNeural",
    "es": "es-ES-ElviraNeural",
    "es-mx": "es-MX-DaliaNeural",
    "es-us": "es-US-PalomaNeural",
    "fa": "fa-IR-DilaraNeural",
    "fil": "fil-PH-BlessicaNeural",
    "fr": "fr-FR-YvetteNeural",
    "fr-ca": "fr-CA-SylvieNeural",
    "gu": "gu-IN-DhwaniNeural",
    "he": "he-IL-HilaNeural",
    "hi": "hi-IN-SwaraNeural",
    "id": "id-ID-GadisNeural",
    "it": "it-IT-ElsaNeural",
    "ja": "ja-JP-NanamiNeural",
    "kn": "kn-IN-SapnaNeural",
    "ko": "ko-KR-SunHiNeural",
    "ml": "ml-IN-SobhanaNeural",
    "mr": "mr-IN-AarohiNeural",
    "ne": "ne-NP-HemkalaNeural",
    "nl": "nl-BE-DenaNeural",
    "pl": "pl-PL-ZofiaNeural",
    "pt": "pt-BR-FranciscaNeural",
    "pt-pt": "pt-PT-RaquelNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "si": "si-LK-ThiliniNeural",
    "sw": "sw-KE-ZuriNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
    "th": "th-TH-PremwadeeNeural",
    "tr": "tr-TR-EmelNeural",
    "uk": "uk-UA-PolinaNeural",
    "ur": "ur-IN-GulNeural",
    "ur-pk": "ur-PK-UzmaNeural",
    "vi": "vi-VN-HoaiMyNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
    "zh-hk": "zh-HK-HiuGaaiNeural",
    "zh-tw": "zh-TW-HsiaoChenNeural",
}

_LATIN_NON_EN_CODES: frozenset[str] = frozenset(
    {
        "af", "az", "bs", "ca", "cs", "cy", "da", "de", "es", "et", "fi",
        "fil", "fr", "ga", "gl", "hr", "hu", "id", "is", "it", "jv", "lt",
        "lv", "ms", "mt", "nb", "nl", "pl", "pt", "ro", "sk", "sl", "so",
        "sq", "su", "sv", "sw", "tr", "uz", "vi",
    }
)
_MARATHI_MARKERS: tuple[str, ...] = (
    "आहे", "आहेत", "नाही", "तुम्ही", "माझं", "माझी", "माझा", "कसे", "कसा", "कशी", "काय", "आपण", "पण",
)
_URDU_ONLY_CHARS: frozenset[str] = frozenset("ٹڈڑںہھےیےگپچژ")

_dynamic_voice_cache: dict[str, str] = {}
_voice_catalog_loaded: bool = False
_voice_catalog_lock = asyncio.Lock()


def _contains_telugu(text: str) -> bool:
    """Return True if the text contains any Telugu Unicode characters (U+0C00-U+0C7F)."""
    return any("\u0C00" <= char <= "\u0C7F" for char in text)


def _normalize_lang(code: str | None) -> str:
    """Normalize a BCP-47 / ISO language tag to lowercase (e.g. 'hi-IN' -> 'hi-in')."""
    if not isinstance(code, str):
        return ""
    return re.sub(r"[^a-z\-]", "", code.strip().lower())


def detect_text_language(text: str, hint_language: str | None = None) -> str:
    """Detect response language from Unicode scripts + optional LLM language hint."""
    sample = text or ""
    hint = _normalize_lang(hint_language)
    hint_base = hint.split("-")[0] if hint else ""

    counts: dict[str, int] = {
        "te": 0, "hi_mr": 0, "ta": 0, "kn": 0, "ml": 0,
        "bn": 0, "gu": 0, "pa": 0, "or": 0, "ar_ur": 0,
        "ko": 0, "ja": 0, "zh": 0, "cyr": 0, "th": 0,
        "he": 0, "el": 0, "si": 0, "latin": 0,
    }

    for ch in sample:
        cp = ord(ch)
        if 0x0C00 <= cp <= 0x0C7F:
            counts["te"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["hi_mr"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["ta"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            counts["kn"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["ml"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["bn"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["gu"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            counts["pa"] += 1
        elif 0x0B00 <= cp <= 0x0B7F:
            counts["or"] += 1
        elif (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F):
            counts["ar_ur"] += 1
        elif 0xAC00 <= cp <= 0xD7AF:
            counts["ko"] += 1
        elif (0x3040 <= cp <= 0x30FF):
            counts["ja"] += 1
        elif 0x4E00 <= cp <= 0x9FFF:
            counts["zh"] += 1
        elif 0x0400 <= cp <= 0x04FF:
            counts["cyr"] += 1
        elif 0x0E00 <= cp <= 0x0E7F:
            counts["th"] += 1
        elif 0x0590 <= cp <= 0x05FF:
            counts["he"] += 1
        elif 0x0370 <= cp <= 0x03FF:
            counts["el"] += 1
        elif 0x0D80 <= cp <= 0x0DFF:
            counts["si"] += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= cp <= 0x024F):
            counts["latin"] += 1

    # Prioritize unambiguous regional/non-Latin scripts if present in the segment.
    non_latin_keys = [k for k in counts if k != "latin" and counts[k] > 0]
    if non_latin_keys:
        if counts["ja"] > 0:
            return "ja"
        dominant = max(non_latin_keys, key=lambda k: counts[k])
        if dominant == "te":
            return "te"
        if dominant == "ta":
            return "ta"
        if dominant == "kn":
            return "kn"
        if dominant == "ml":
            return "ml"
        if dominant == "bn":
            return hint if hint in ("bn-bd", "bn-in") else "bn"
        if dominant == "gu":
            return "gu"
        if dominant == "pa":
            return "pa"
        if dominant == "or":
            return "or"
        if dominant == "ko":
            return "ko"
        if dominant == "zh":
            return hint if hint in ("zh-tw", "zh-hk") else "zh"
        if dominant == "th":
            return "th"
        if dominant == "he":
            return "he"
        if dominant == "el":
            return "el"
        if dominant == "si":
            return "si"
        if dominant == "cyr":
            return hint_base if hint_base in ("ru", "uk", "bg", "sr", "mk") else "ru"
        if dominant == "hi_mr":
            if hint_base in ("mr", "ne", "hi"):
                return hint_base
            if "\u0933" in sample or any(marker in sample for marker in _MARATHI_MARKERS):
                return "mr"
            return "hi"
        if dominant == "ar_ur":
            if hint in ("ur-pk", "ur-in"):
                return hint
            if hint_base in ("ur", "fa", "ps", "ar"):
                return hint_base
            if any(ch in _URDU_ONLY_CHARS for ch in sample):
                return "ur"
            return "ar"

    # Purely Latin segment: honor non-English Latin hint (e.g. es/fr/de/vi/id), else English.
    if hint in NATIVE_FEMALE_VOICES and hint_base in _LATIN_NON_EN_CODES:
        return hint
    if hint_base in _LATIN_NON_EN_CODES:
        return hint_base
    if hint in ("en-us", "en-gb", "en-in"):
        return hint
    return "en"


def _configured_voice_for_lang(lang_code: str) -> str | None:
    """Return configured or verified female voice for lang_code, or None if unavailable."""
    norm = _normalize_lang(lang_code)
    base = norm.split("-")[0] if norm else ""
    if base == "te" and settings.tts_voice_te:
        return settings.tts_voice_te
    if norm == "en-in" or (base == "en" and norm not in NATIVE_FEMALE_VOICES):
        return settings.tts_voice_en
    if norm in NATIVE_FEMALE_VOICES:
        return NATIVE_FEMALE_VOICES[norm]
    if base in NATIVE_FEMALE_VOICES:
        return NATIVE_FEMALE_VOICES[base]
    if norm in _dynamic_voice_cache:
        return _dynamic_voice_cache[norm]
    if base in _dynamic_voice_cache:
        return _dynamic_voice_cache[base]
    return None


def _select_voice(
    text: str,
    explicit_voice: str | None = None,
    language: str | None = None,
) -> str:
    """Synchronously select the best female voice for text + optional language hint."""
    if explicit_voice and explicit_voice.strip():
        return explicit_voice.strip()
    detected = detect_text_language(text, hint_language=language)
    return _configured_voice_for_lang(detected) or settings.tts_voice_en


async def _load_dynamic_female_voices() -> None:
    """Populate fallback catalog from edge_tts.list_voices() once if an unmapped code appears."""
    global _voice_catalog_loaded
    async with _voice_catalog_lock:
        if _voice_catalog_loaded:
            return
        try:
            voices = await edge_tts.list_voices()
            # Store Female voices first, then Male only if a language has zero Female voices.
            for gender in ("Female", "Male"):
                for item in voices:
                    if item.get("Gender") != gender:
                        continue
                    locale = _normalize_lang(item.get("Locale", ""))
                    short = str(item.get("ShortName") or "").strip()
                    if not locale or not short:
                        continue
                    base = locale.split("-")[0]
                    _dynamic_voice_cache.setdefault(locale, short)
                    _dynamic_voice_cache.setdefault(base, short)
        except Exception as exc:
            logger.warning("Could not query edge-tts voice catalog (%s)", type(exc).__name__)
        finally:
            _voice_catalog_loaded = True


async def _resolve_voice_async(
    text: str,
    explicit_voice: str | None = None,
    language: str | None = None,
) -> tuple[str, str, bool]:
    """Resolve (voice_name, detected_lang, fallback_used), querying dynamic catalog if needed."""
    if explicit_voice and explicit_voice.strip():
        detected = detect_text_language(text, hint_language=language)
        return explicit_voice.strip(), detected, False

    detected = detect_text_language(text, hint_language=language)
    voice = _configured_voice_for_lang(detected)
    if voice:
        return voice, detected, False

    await _load_dynamic_female_voices()
    voice = _configured_voice_for_lang(detected)
    if voice:
        return voice, detected, False

    logger.warning(
        "No native edge-tts voice available for language '%s'; falling back to '%s'.",
        detected,
        settings.tts_voice_en,
    )
    return settings.tts_voice_en, detected, True


def _split_speech_segments(text: str, max_chars: int = _MAX_SEGMENT_CHARS) -> list[str]:
    """Split long replies on natural sentence/clause boundaries for clear voice output."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    # Split at sentence-ending punctuation first (including Indic danda, Arabic, and CJK).
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।॥؟。！？])\s+", cleaned) if s.strip()]
    segments: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                segments.append(current)
                current = ""
            # Split overly long sentences cleanly on commas/words.
            parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+", sentence) if p.strip()]
            for part in parts:
                if len(part) <= max_chars:
                    if current and len(current) + 1 + len(part) <= max_chars:
                        current = f"{current} {part}"
                    else:
                        if current:
                            segments.append(current)
                        current = part
                else:
                    if current:
                        segments.append(current)
                        current = ""
                    words = part.split()
                    chunk = ""
                    for word in words:
                        if chunk and len(chunk) + 1 + len(word) <= max_chars:
                            chunk = f"{chunk} {word}"
                        else:
                            if chunk:
                                segments.append(chunk)
                            chunk = word
                    if chunk:
                        segments.append(chunk)
        elif current and len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            if current:
                segments.append(current)
            current = sentence

    if current:
        segments.append(current)

    return segments or [cleaned]


def stop_speaking() -> None:
    """Immediately stop any active TTS audio playback safely."""
    try:
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
    except Exception as exc:
        logger.warning("Failed while stopping TTS playback (%s)", type(exc).__name__)


def _cleanup_mixer() -> None:
    """Stop playback and release pygame.mixer resources safely."""
    try:
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            if hasattr(pygame.mixer.music, "unload"):
                pygame.mixer.music.unload()
            pygame.mixer.quit()
    except Exception as exc:
        logger.warning("Failed while cleaning up pygame.mixer (%s)", type(exc).__name__)


def _remove_temp_file(temp_path: str | None) -> None:
    """Delete a temporary MP3 file if it still exists."""
    if not temp_path:
        return
    try:
        Path(temp_path).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not delete temporary TTS file (%s)", type(exc).__name__)


async def _synthesize_segment_mp3(segment_text: str, voice: str) -> str:
    """Synthesize a single speech segment to a temporary MP3 file and return its path."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
        temp_path = tmp_file.name

    try:
        communicate = edge_tts.Communicate(text=segment_text, voice=voice)
        await communicate.save(temp_path)
        return temp_path
    except Exception:
        _remove_temp_file(temp_path)
        raise


async def _synthesize_segment_with_fallback(
    segment_text: str,
    preferred_voice: str,
) -> tuple[str, str, bool]:
    """Synthesize MP3 with preferred_voice, retrying once with English fallback if needed."""
    try:
        path = await _synthesize_segment_mp3(segment_text, preferred_voice)
        return path, preferred_voice, False
    except Exception as exc:
        if preferred_voice == settings.tts_voice_en:
            raise
        logger.warning(
            "Preferred voice '%s' failed (%s); falling back to '%s'.",
            preferred_voice,
            type(exc).__name__,
            settings.tts_voice_en,
        )
        path = await _synthesize_segment_mp3(segment_text, settings.tts_voice_en)
        return path, settings.tts_voice_en, True


async def _synthesize_bytes_mp3(text: str, voice: str) -> bytes:
    """Synthesize text directly to in-memory MP3 bytes via edge-tts."""
    communicate = edge_tts.Communicate(text=text, voice=voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            buf.write(chunk["data"])
    audio_bytes = buf.getvalue()
    if not audio_bytes:
        raise RuntimeError("edge-tts returned empty audio stream.")
    return audio_bytes


async def synthesize_speech_bytes(
    text: str,
    voice: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Generate MP3 speech bytes in memory for browser playback in cloud/web mode."""
    clean_text = " ".join((text or "").split()).strip()
    selected_voice, detected_lang, fallback_used = await _resolve_voice_async(
        clean_text,
        explicit_voice=voice,
        language=language,
    )

    if not clean_text:
        return {
            "success": False,
            "audio_bytes": b"",
            "media_type": "audio/mpeg",
            "voice": selected_voice,
            "language": detected_lang,
            "fallback_used": fallback_used,
            "message": "Text cannot be empty or whitespace-only.",
        }

    started = time.perf_counter()
    try:
        try:
            audio_bytes = await _synthesize_bytes_mp3(clean_text, selected_voice)
            actual_voice = selected_voice
        except Exception as exc:
            if selected_voice == settings.tts_voice_en:
                raise
            logger.warning(
                "Cloud TTS preferred voice '%s' failed (%s); falling back to '%s'.",
                selected_voice,
                type(exc).__name__,
                settings.tts_voice_en,
            )
            audio_bytes = await _synthesize_bytes_mp3(clean_text, settings.tts_voice_en)
            actual_voice = settings.tts_voice_en
            fallback_used = True

        tts_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return {
            "success": True,
            "audio_bytes": audio_bytes,
            "media_type": "audio/mpeg",
            "voice": actual_voice,
            "language": detected_lang,
            "fallback_used": fallback_used,
            "tts_ms": tts_ms,
            "message": "Audio synthesized successfully.",
        }
    except Exception as exc:
        logger.error("Cloud TTS synthesis failed (%s: %s)", type(exc).__name__, exc)
        return {
            "success": False,
            "audio_bytes": b"",
            "media_type": "audio/mpeg",
            "voice": selected_voice,
            "language": detected_lang,
            "fallback_used": fallback_used,
            "message": f"Text-to-speech failed ({type(exc).__name__}): {exc}",
        }


async def speak_text(
    text: str,
    voice: str | None = None,
    stop_event: threading.Event | None = None,
    language: str | None = None,
) -> dict[str, str | bool | float | int]:
    """Convert text to speech segments with lookahead generation and play via pygame.mixer."""
    clean_text = (text or "").strip()
    selected_voice, detected_lang, fallback_used = await _resolve_voice_async(
        clean_text,
        explicit_voice=voice,
        language=language,
    )

    if not clean_text:
        return {
            "success": False,
            "cancelled": False,
            "voice": selected_voice,
            "language": detected_lang,
            "fallback_used": fallback_used,
            "message": "Text cannot be empty or whitespace-only.",
        }

    if stop_event and stop_event.is_set():
        return {
            "success": False,
            "cancelled": True,
            "voice": selected_voice,
            "language": detected_lang,
            "fallback_used": fallback_used,
            "message": "Speech stopped.",
        }

    segments = _split_speech_segments(clean_text)
    temp_files: list[str] = []
    prefetch_task: asyncio.Task[tuple[str, str, bool]] | None = None
    total_started = time.perf_counter()

    try:
        logger.info(
            "Generating speech (%d segment(s), lang=%s, voice=%s)",
            len(segments),
            detected_lang,
            selected_voice,
        )
        gen_started = time.perf_counter()
        next_mp3, actual_voice, seg_fallback = await _synthesize_segment_with_fallback(
            segments[0], selected_voice
        )
        selected_voice = actual_voice
        fallback_used = fallback_used or seg_fallback
        temp_files.append(next_mp3)
        first_gen_ms = round((time.perf_counter() - gen_started) * 1000.0, 1)

        if stop_event and stop_event.is_set():
            return {
                "success": False,
                "cancelled": True,
                "voice": selected_voice,
                "language": detected_lang,
                "fallback_used": fallback_used,
                "message": "Speech stopped.",
            }

        if not pygame.mixer.get_init():
            pygame.mixer.init()

        for idx in range(len(segments)):
            if stop_event and stop_event.is_set():
                return {
                    "success": False,
                    "cancelled": True,
                    "voice": selected_voice,
                    "language": detected_lang,
                    "fallback_used": fallback_used,
                    "message": "Speech stopped.",
                }

            current_mp3 = next_mp3
            # Prefetch the next segment in parallel while current_mp3 plays.
            if idx + 1 < len(segments):
                seg_voice, _, seg_fb = await _resolve_voice_async(
                    segments[idx + 1],
                    explicit_voice=voice,
                    language=language,
                )
                fallback_used = fallback_used or seg_fb
                prefetch_task = asyncio.create_task(
                    _synthesize_segment_with_fallback(segments[idx + 1], seg_voice)
                )
            else:
                prefetch_task = None

            pygame.mixer.music.load(current_mp3)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                if stop_event and stop_event.is_set():
                    pygame.mixer.music.stop()
                    return {
                        "success": False,
                        "cancelled": True,
                        "voice": selected_voice,
                        "language": detected_lang,
                        "fallback_used": fallback_used,
                        "message": "Speech stopped.",
                    }
                await asyncio.sleep(0.05)

            if hasattr(pygame.mixer.music, "unload"):
                pygame.mixer.music.unload()

            if prefetch_task is not None:
                next_mp3, _, next_fb = await prefetch_task
                fallback_used = fallback_used or next_fb
                prefetch_task = None
                temp_files.append(next_mp3)

        total_ms = round((time.perf_counter() - total_started) * 1000.0, 1)
        logger.info(
            "TTS completed (%d segment(s), lang=%s, first_gen=%.1f ms, total=%.1f ms)",
            len(segments),
            detected_lang,
            first_gen_ms,
            total_ms,
        )
        return {
            "success": True,
            "cancelled": False,
            "voice": selected_voice,
            "language": detected_lang,
            "fallback_used": fallback_used,
            "message": "Speech playback completed.",
            "segments": len(segments),
            "tts_ms": total_ms,
        }
    except Exception as exc:
        logger.error("TTS playback failed (%s: %s)", type(exc).__name__, exc)
        return {
            "success": False,
            "cancelled": False,
            "voice": selected_voice,
            "language": detected_lang,
            "fallback_used": fallback_used,
            "message": f"Text-to-speech failed ({type(exc).__name__}): {exc}",
        }
    finally:
        if prefetch_task is not None:
            if not prefetch_task.done():
                prefetch_task.cancel()
            try:
                extra_path, _, _ = await prefetch_task
                temp_files.append(extra_path)
            except Exception:
                pass
        _cleanup_mixer()
        for path in temp_files:
            _remove_temp_file(path)
