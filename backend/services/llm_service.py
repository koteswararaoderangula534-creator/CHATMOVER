"""Online AI integration service (Google Gemini API).

Connects ChatMover to Google Gemini using a cached google-genai Client,
injects layered long-term memory context, extracts/updates important personal
facts in the same single API call, and logs response latency.
"""

import json
import re
import threading
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from backend.config.personality import (
    ALLOWED_ACTIONS,
    ALLOWED_MOODS,
    DEFAULT_ACTION,
    DEFAULT_MOOD,
    SYSTEM_PROMPT,
)
from backend.config.settings import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Matches common emoji/symbol ranges so spoken replies stay clean and readable.
_EMOJI_PATTERN = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+")
_VALID_ROLES: tuple[str, ...] = ("user", "model")
_MAX_OUTPUT_TOKENS: int = 1024
_MAX_SUMMARY_CHARS: int = 320
_MAX_ARCHIVE_CHARS: int = 280

# Shared fallback reply constants (imported by orchestrator.py so failed turns are not saved)
EMPTY_QUESTION_REPLY: str = "Please ask me a question so I can help."
MISSING_KEY_REPLY: str = "My AI brain is not configured with an API key yet."
API_ERROR_REPLY: str = "Sorry, I could not reach my AI brain right now. Please try again in a moment."
FALLBACK_REPLIES: frozenset[str] = frozenset(
    {
        EMPTY_QUESTION_REPLY,
        MISSING_KEY_REPLY,
        API_ERROR_REPLY,
    }
)

_client_lock = threading.Lock()
_cached_client: genai.Client | None = None
_cached_api_key: str = ""


class _MemoryUpdateSchema(BaseModel):
    """Optional long-term personal memory extracted or corrected from the user's message."""

    key: str = Field(
        description=(
            "Stable lowercase key like 'user_identity:name', 'project:mini_ai_companion', "
            "'preference:language', or 'goal:ml'. Reuse the same key when updating an old fact."
        )
    )
    category: str = Field(
        description=(
            "One of: identity, preference, goal, interest, project, decision, learning, plan, fact."
        )
    )
    content: str = Field(description="Concise factual statement to remember (never store secrets).")


class _GeminiReplySchema(BaseModel):
    """Structured JSON schema expected from Gemini."""

    reply: str = Field(description="Plain spoken reply in the target language, with no emojis or markdown.")
    language: str = Field(
        default="en",
        description=(
            "Primary ISO 639-1 or BCP-47 language code of 'reply' "
            "(e.g. 'te', 'en', 'hi', 'ta', 'kn', 'ml', 'mr', 'bn', 'gu', 'pa', 'ur', 'or', 'es', 'fr', 'de', 'ja')."
        ),
    )
    mood: str = Field(description="One allowed eye mood for the robot.")
    action: str = Field(description="One allowed physical action for the robot.")
    memory_updates: list[_MemoryUpdateSchema] = Field(
        default_factory=list,
        description=(
            "Only include genuinely useful long-term personal facts, preferences, goals, projects, "
            "decisions, learning progress, plans, or corrections from the user's latest message. "
            "Leave empty for casual greetings or ordinary questions."
        ),
    )


def _get_client() -> genai.Client:
    """Reuse a single genai.Client instance across calls for lower latency."""
    global _cached_client, _cached_api_key
    api_key = settings.gemini_api_key.strip()
    with _client_lock:
        if _cached_client is None or _cached_api_key != api_key:
            _cached_client = genai.Client(api_key=api_key)
            _cached_api_key = api_key
        return _cached_client


def _clean_reply_text(text: str) -> str:
    """Remove any stray emojis and normalize whitespace in spoken replies."""
    without_emojis = _EMOJI_PATTERN.sub("", text)
    return " ".join(without_emojis.split()).strip()


def _validate_choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    """Ensure mood or action matches our allowed list, otherwise use default."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in allowed:
            return normalized
    return default


def _normalize_language_code(value: Any) -> str:
    """Normalize an optional ISO/BCP-47 language code like 'hi-IN' or 'ta' cleanly."""
    if not isinstance(value, str):
        return ""
    cleaned = re.sub(r"[^a-zA-Z\-]", "", value.strip().lower())
    if not cleaned:
        return ""
    return cleaned[:12]


def _build_safe_response(
    reply: str,
    mood: str = DEFAULT_MOOD,
    action: str = DEFAULT_ACTION,
    language: Any = "",
    memory_updates: list[dict[str, str]] | None = None,
    llm_ms: float = 0.0,
) -> dict[str, Any]:
    """Build and validate the final companion response dictionary."""
    clean_reply = _clean_reply_text(reply) or "I am here and ready to help."
    return {
        "reply": clean_reply,
        "language": _normalize_language_code(language),
        "mood": _validate_choice(mood, ALLOWED_MOODS, DEFAULT_MOOD),
        "action": _validate_choice(action, ALLOWED_ACTIONS, DEFAULT_ACTION),
        "memory_updates": memory_updates or [],
        "llm_ms": llm_ms,
    }


def _extract_payload(response: Any) -> dict[str, Any]:
    """Extract reply, mood, action, and memory_updates from Gemini's response safely."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, _GeminiReplySchema):
        return parsed.model_dump()
    if isinstance(parsed, dict):
        return parsed

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        return {}

    try:
        data = json.loads(raw_text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        return {"reply": raw_text, "mood": DEFAULT_MOOD, "action": DEFAULT_ACTION, "memory_updates": []}

    return {}


def _sanitize_error(error: Exception) -> str:
    """Format an error message while ensuring no API key is ever exposed."""
    message = str(error)
    if settings.gemini_api_key:
        message = message.replace(settings.gemini_api_key, "[REDACTED]")
    return f"{type(error).__name__}: {message}"


def _truncate_snippet(text: str, max_chars: int) -> str:
    """Compact retrieved context snippets safely without cutting off short phrases."""
    clean = " ".join((text or "").split()).strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def _build_thinking_config(model_name: str) -> types.ThinkingConfig | None:
    """Return the lowest-latency compatible ThinkingConfig for the configured Gemini model."""
    normalized = (model_name or "").strip().lower()
    if not normalized:
        return None
    if "2.5" in normalized and "pro" not in normalized:
        return types.ThinkingConfig(thinking_budget=0)
    if "gemini-3" in normalized or "3." in normalized:
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
    return None


def _build_system_instruction(memory_context: dict[str, Any] | None = None) -> str:
    """Combine base personality prompt with compact long-term facts, summaries, and archive hits."""
    if not memory_context:
        return SYSTEM_PROMPT

    sections: list[str] = [SYSTEM_PROMPT]

    facts = memory_context.get("facts") or []
    if facts:
        fact_lines = [
            f"- [{f.get('category', 'fact')}] {_truncate_snippet(str(f.get('content', '')), 200)}"
            for f in facts
            if f.get("content")
        ]
        if fact_lines:
            sections.append("Long-Term Personal Memory:\n" + "\n".join(fact_lines))

    summaries = memory_context.get("session_summaries") or []
    if summaries:
        sum_lines = [
            f"- Session ({str(s.get('updated_at', ''))[:10]}): {_truncate_snippet(str(s.get('summary', '')), _MAX_SUMMARY_CHARS)}"
            for s in summaries
            if s.get("summary")
        ]
        if sum_lines:
            sections.append("Earlier Session Summaries:\n" + "\n".join(sum_lines))

    archive = memory_context.get("archive_matches") or []
    if archive:
        arch_lines = [
            f"- [{str(m.get('created_at', ''))[:10]} | {m.get('role', 'user')}]: "
            f"{_truncate_snippet(str(m.get('text') or m.get('content', '')), _MAX_ARCHIVE_CHARS)}"
            for m in archive
            if (m.get("text") or m.get("content"))
        ]
        if arch_lines:
            sections.append("Relevant Past Conversation Archive:\n" + "\n".join(arch_lines))

    return "\n\n".join(sections)


def _build_conversation_contents(
    user_question: str,
    history: list[dict[str, str]] | None = None,
) -> list[types.Content]:
    """Convert valid history turns into alternating user/model Content turns plus the new question."""
    contents: list[types.Content] = []
    expected_role = "user"

    if history:
        for entry in history:
            if not isinstance(entry, dict):
                continue
            role = entry.get("role")
            text = entry.get("text")
            if role not in _VALID_ROLES or not isinstance(text, str):
                continue

            clean_text = text.strip()
            if not clean_text or role != expected_role:
                continue

            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=clean_text)],
                )
            )
            expected_role = "model" if role == "user" else "user"

    if contents and contents[-1].role == "user":
        contents.pop()

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_question)],
        )
    )
    return contents


def generate_reply_with_memory(
    user_question: str,
    history: list[dict[str, str]] | None = None,
    memory_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send question, history, and retrieved long-term memory to Gemini with timing logs."""
    question = (user_question or "").strip()
    if not question:
        return _build_safe_response(reply=EMPTY_QUESTION_REPLY, mood="curious", action=DEFAULT_ACTION)

    if not settings.gemini_api_key.strip():
        logger.error("Gemini API key is missing in settings.")
        return _build_safe_response(reply=MISSING_KEY_REPLY, mood=DEFAULT_MOOD, action=DEFAULT_ACTION)

    started = time.perf_counter()
    try:
        client = _get_client()
        system_instruction = _build_system_instruction(memory_context)
        contents = _build_conversation_contents(question, history=history)
        thinking_cfg = _build_thinking_config(settings.gemini_model)

        # Keep single-shot structured JSON output so mood, action, and memory_updates
        # stay atomic without breaking schema validation (future streaming requires splitting JSON).
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": _GeminiReplySchema,
            "temperature": 0.7,
            "max_output_tokens": _MAX_OUTPUT_TOKENS,
        }
        if thinking_cfg is not None:
            config_kwargs["thinking_config"] = thinking_cfg

        try:
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            if thinking_cfg is not None and "thinking" in str(exc).lower():
                logger.warning(
                    "Model %s rejected thinking_config; retrying with default model settings.",
                    settings.gemini_model,
                )
                config_kwargs.pop("thinking_config", None)
                response = client.models.generate_content(
                    model=settings.gemini_model,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
            else:
                raise

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.info("Gemini LLM completed in %.1f ms", elapsed_ms)

        payload = _extract_payload(response)
        raw_updates = payload.get("memory_updates")
        clean_updates = raw_updates if isinstance(raw_updates, list) else []

        return _build_safe_response(
            reply=str(payload.get("reply") or ""),
            mood=payload.get("mood"),
            action=payload.get("action"),
            language=payload.get("language"),
            memory_updates=clean_updates,
            llm_ms=elapsed_ms,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.error("Gemini request failed after %.1f ms (%s)", elapsed_ms, _sanitize_error(exc))
        return _build_safe_response(
            reply=API_ERROR_REPLY,
            mood=DEFAULT_MOOD,
            action=DEFAULT_ACTION,
            llm_ms=elapsed_ms,
        )


def generate_reply(
    user_question: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, str]:
    """Backward-compatible wrapper returning only reply, mood, and action."""
    full = generate_reply_with_memory(user_question=user_question, history=history)
    return {
        "reply": str(full["reply"]),
        "mood": str(full["mood"]),
        "action": str(full["action"]),
    }
