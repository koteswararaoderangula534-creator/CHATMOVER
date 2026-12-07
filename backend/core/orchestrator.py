"""Conversation orchestrator for ChatMover.

Coordinates text conversations, layered long-term SQLite memory (FTS5 archive,
personal facts, session summaries), offline "ChatMover" wake-word standby
monitoring, continuous VAD voice sessions, and standalone "No" stop command.
"""

import asyncio
from collections import deque
import inspect
import re
import threading
import time
from typing import Any
import uuid

from backend.config.personality import DEFAULT_ACTION, DEFAULT_MOOD
from backend.config.settings import settings
from backend.core.state import RobotState, get_state, set_state
from backend.services.llm_service import FALLBACK_REPLIES, generate_reply_with_memory
from backend.services.memory_service import (
    clear_memory,
    delete_memory_by_id,
    extract_rule_based_memories,
    get_all_memories,
    get_recent_messages,
    init_db,
    load_recent_pairs,
    persist_turn_bundle,
    retrieve_memory_context,
    search_conversations,
    update_memory_by_id,
)
from backend.services.stt_service import listen_for_utterance
from backend.services.tts_service import speak_text, stop_speaking
from backend.services.wake_word_service import is_wake_word_available, wait_for_wake_word
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Short-term conversation window in RAM (5 pairs = 10 messages), backed by full SQLite archive.
_MAX_HISTORY_PAIRS: int = 5
_conversation_history: deque[tuple[str, str]] = deque(maxlen=_MAX_HISTORY_PAIRS)
_current_session_id: str = f"session_{uuid.uuid4().hex[:12]}"
_memory_loaded: bool = False
_history_lock = asyncio.Lock()

# Standalone spoken stop command recognized locally after STT without calling Gemini LLM.
_VOICE_STOP_COMMANDS: frozenset[str] = frozenset({"no"})

# Continuous voice session & standby wake-word state (mutually exclusive mic ownership)
_POST_SPEECH_COOLDOWN_SECONDS: float = 0.45
_session_lock = asyncio.Lock()

_voice_session_task: asyncio.Task[None] | None = None
_voice_stop_event: threading.Event | None = None
_voice_session_active: bool = False
_voice_session_id: int = 0

_wake_word_task: asyncio.Task[None] | None = None
_wake_word_stop_event: threading.Event | None = None
_wake_word_active: bool = False
_wake_word_id: int = 0

_voice_events: deque[dict[str, Any]] = deque(maxlen=60)
_next_event_id: int = 1

# Background SQLite persistence & serialized chat TTS coordination
_pending_db_tasks: set[asyncio.Task[None]] = set()
_tts_playback_lock = asyncio.Lock()
_chat_tts_control_lock = asyncio.Lock()
_chat_tts_task: asyncio.Task[None] | None = None
_chat_tts_stop_event: threading.Event | None = None
_chat_tts_generation: int = 0
_chat_tts_active: bool = False
_chat_tts_resume_wake_word: bool = False
_chat_tts_resume_voice_session: bool = False
_chat_tts_prev_state: RobotState | None = None


def _normalize_spoken_command(text: str) -> str:
    """Lowercase and normalize punctuation/spaces for reliable stop-command matching."""
    without_apostrophes = re.sub(r"['’`]", "", text.lower())
    without_punct = re.sub(r"[^\w\s]", " ", without_apostrophes)
    return " ".join(without_punct.split()).strip()


def is_voice_stop_command(transcription: str) -> bool:
    """Return True only when spoken transcription is standalone 'No' (never in longer sentences)."""
    raw = (transcription or "").strip()
    if not raw or raw.endswith("?"):
        return False

    normalized = _normalize_spoken_command(raw)
    return normalized in _VOICE_STOP_COMMANDS


def _is_successful_reply(result: Any) -> bool:
    """Return True if llm_service returned a real Gemini reply rather than an error fallback."""
    if not isinstance(result, dict):
        return False
    reply_text = str(result.get("reply") or "").strip()
    return bool(reply_text) and reply_text not in FALLBACK_REPLIES


def _build_history_snapshot() -> list[dict[str, str]]:
    """Expand stored (user, model) pairs into the history list format for Gemini."""
    history: list[dict[str, str]] = []
    for user_text, model_text in _conversation_history:
        history.append({"role": "user", "text": user_text})
        history.append({"role": "model", "text": model_text})
    return history


def _ensure_memory_loaded_sync() -> None:
    """Initialize SQLite and load recent conversation pairs into RAM once."""
    global _memory_loaded
    if _memory_loaded:
        return
    init_db()
    recent_pairs = load_recent_pairs(max_pairs=_MAX_HISTORY_PAIRS)
    _conversation_history.clear()
    for pair in recent_pairs:
        _conversation_history.append(pair)
    _memory_loaded = True
    if recent_pairs:
        logger.info("Loaded %d recent conversation pairs from SQLite memory.", len(recent_pairs))


async def flush_pending_db_writes() -> None:
    """Wait for any queued background SQLite persistence tasks to finish safely."""
    pending = [task for task in list(_pending_db_tasks) if not task.done()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def initialize_memory() -> None:
    """Initialize persistent SQLite storage and warm RAM history on startup."""
    await flush_pending_db_writes()
    async with _history_lock:
        await asyncio.to_thread(_ensure_memory_loaded_sync)


def _push_voice_event(event_type: str, **payload: Any) -> None:
    """Record a voice session event so the frontend can display turns live."""
    global _next_event_id
    _voice_events.append({"id": _next_event_id, "type": event_type, **payload})
    _next_event_id += 1


def get_voice_events(after_id: int = 0) -> list[dict[str, Any]]:
    """Return voice session events with id greater than after_id."""
    return [event for event in _voice_events if event["id"] > after_id]


def get_latest_event_id() -> int:
    """Return the most recently assigned voice event ID."""
    return _next_event_id - 1


def is_voice_session_active() -> bool:
    """Return True while a continuous hands-free voice session is running."""
    return _voice_session_active


def is_wake_word_active() -> bool:
    """Return True while offline standby wake-word monitoring is running."""
    return _wake_word_active


def is_chat_tts_active() -> bool:
    """Return True while a text-chat reply is actively playing via TTS."""
    return _chat_tts_active


async def clear_conversation_history(scope: str = "all", confirm: bool = False) -> bool:
    """Safely clear selected RAM and SQLite memory only when confirm=True."""
    if not confirm:
        return False

    clean_scope = (scope or "all").strip().lower()
    if clean_scope not in ("archive", "facts", "all"):
        return False

    await flush_pending_db_writes()
    async with _history_lock:
        if clean_scope in ("archive", "all"):
            _conversation_history.clear()
        cleared = await asyncio.to_thread(clear_memory, clean_scope, True)
    if cleared:
        logger.info("Conversation memory cleared (scope=%s).", clean_scope)
    return cleared


async def get_saved_conversation_messages(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent persisted messages from SQLite safely."""
    await initialize_memory()
    return await asyncio.to_thread(get_recent_messages, limit)


async def search_conversation_history(query: str, limit: int = 20) -> list[dict[str, Any]]:
    """Search historical SQLite conversations using FTS5."""
    await initialize_memory()
    return await asyncio.to_thread(search_conversations, query, limit)


async def list_long_term_memories(limit: int = 50) -> list[dict[str, Any]]:
    """Return stored long-term personal memories."""
    await initialize_memory()
    return await asyncio.to_thread(get_all_memories, limit)


async def correct_long_term_memory(
    memory_id: int,
    content: str,
    category: str | None = None,
) -> bool:
    """Update or correct an existing long-term memory by ID."""
    await initialize_memory()
    return await asyncio.to_thread(update_memory_by_id, memory_id, content, category)


async def remove_long_term_memory(memory_id: int) -> bool:
    """Delete a specific long-term memory entry by ID."""
    await initialize_memory()
    return await asyncio.to_thread(delete_memory_by_id, memory_id)


def _persist_turn_and_memories_sync(
    user_text: str,
    reply_text: str,
    mood_text: str,
    action_text: str,
    source: str,
    session_id: str,
    llm_memory_updates: list[dict[str, Any]],
    language: str = "",
) -> dict[str, Any]:
    """Persist conversation turn and extracted long-term memories in one SQLite transaction."""
    merged: dict[str, dict[str, Any]] = {}
    for item in extract_rule_based_memories(user_text):
        merged[item["key"]] = item
    for item in llm_memory_updates:
        if isinstance(item, dict) and item.get("key") and item.get("content"):
            merged[str(item["key"])] = item

    meta: dict[str, Any] = {"action": action_text}
    if language:
        meta["language"] = language

    result = persist_turn_bundle(
        user_text=user_text,
        model_text=reply_text,
        mood=mood_text,
        source=source,
        session_id=session_id,
        metadata=meta,
        memories=list(merged.values()),
    )
    logger.info(
        "SQLite persistence completed in %.2f ms (saved=%s, memories=%d)",
        float(result.get("db_ms", 0.0)),
        bool(result.get("saved")),
        int(result.get("memories_saved", 0)),
    )
    return result


async def _run_background_persistence(
    user_text: str,
    reply_text: str,
    mood_text: str,
    action_text: str,
    source: str,
    session_id: str,
    llm_memory_updates: list[dict[str, Any]],
    language: str = "",
) -> None:
    """Execute bundled SQLite persistence in a background thread safely."""
    try:
        await asyncio.to_thread(
            _persist_turn_and_memories_sync,
            user_text,
            reply_text,
            mood_text,
            action_text,
            source,
            session_id,
            llm_memory_updates,
            language,
        )
    except Exception as exc:
        logger.error("Background SQLite persistence failed (%s)", type(exc).__name__)


def _queue_background_persistence(
    user_text: str,
    reply_text: str,
    mood_text: str,
    action_text: str,
    source: str,
    session_id: str,
    llm_memory_updates: list[dict[str, Any]],
    language: str = "",
) -> None:
    """Schedule non-blocking database persistence and track it for safe shutdown."""
    task = asyncio.create_task(
        _run_background_persistence(
            user_text,
            reply_text,
            mood_text,
            action_text,
            source,
            session_id,
            llm_memory_updates,
            language,
        )
    )
    _pending_db_tasks.add(task)
    task.add_done_callback(_pending_db_tasks.discard)


async def _pause_voice_session_for_chat_tts() -> None:
    """Cleanly stop active listening mic stream so text-chat TTS can speak without echo."""
    global _voice_session_task, _voice_stop_event, _voice_session_active, _voice_session_id

    async with _session_lock:
        if not _voice_session_active and _voice_session_task is None:
            return
        _voice_session_active = False
        _voice_session_id += 1
        if _voice_stop_event is not None:
            _voice_stop_event.set()
        stop_speaking()
        voice_task = _voice_session_task
        _voice_session_task = None
        _voice_stop_event = None

    await _await_task_quietly(voice_task, timeout=1.5)


async def _invoke_speak_text(
    reply_text: str,
    stop_event: threading.Event,
    language: str = "",
) -> dict[str, Any]:
    """Call speak_text passing language when supported, preserving 3-arg wrapper compatibility."""
    target = getattr(speak_text, "side_effect", None) or speak_text
    params = inspect.signature(target).parameters if callable(target) else {}
    if "language" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return await speak_text(reply_text, stop_event=stop_event, language=language or None)
    return await speak_text(reply_text, stop_event=stop_event)


async def _chat_tts_worker(
    generation: int,
    reply_text: str,
    stop_event: threading.Event,
    language: str = "",
) -> None:
    """Speak a text-chat reply in the background while coordinating voice/wake-word & state."""
    global _chat_tts_active, _chat_tts_resume_wake_word, _chat_tts_resume_voice_session
    global _chat_tts_prev_state, _chat_tts_task, _chat_tts_stop_event

    wake_task_to_wait: asyncio.Task[None] | None = None
    is_latest = False
    resume_voice = False
    resume_wake = False
    prev_state: RobotState | None = None

    try:
        # Pause any active voice listening stream first so mic closes before speaker output starts.
        await _pause_voice_session_for_chat_tts()

        if generation != _chat_tts_generation or stop_event.is_set():
            return

        async with _tts_playback_lock:
            if generation != _chat_tts_generation or stop_event.is_set() or _voice_session_active:
                return

            # Pause wake-word monitoring cleanly before opening speaker output to prevent echo loops.
            async with _session_lock:
                if generation != _chat_tts_generation or stop_event.is_set() or _voice_session_active:
                    return
                if _chat_tts_prev_state is None and get_state() != RobotState.SPEAKING:
                    _chat_tts_prev_state = get_state()
                if _wake_word_active:
                    _chat_tts_resume_wake_word = True
                    wake_task_to_wait = await _stop_wake_word_locked()

            await _await_task_quietly(wake_task_to_wait)

            if generation != _chat_tts_generation or stop_event.is_set() or _voice_session_active:
                return

            _chat_tts_active = True
            set_state(RobotState.SPEAKING)
            tts_result = await _invoke_speak_text(
                reply_text,
                stop_event=stop_event,
                language=language,
            )

            if generation == _chat_tts_generation and not stop_event.is_set() and not _voice_session_active:
                if not tts_result.get("success") and not tts_result.get("cancelled"):
                    logger.warning(
                        "Chat auto-TTS skipped or failed: %s",
                        tts_result.get("message") or "unknown error",
                    )
                else:
                    # Brief acoustic cooldown so speaker echo fades before mic reopens.
                    elapsed = 0.0
                    while elapsed < _POST_SPEECH_COOLDOWN_SECONDS:
                        if generation != _chat_tts_generation or stop_event.is_set() or _voice_session_active:
                            break
                        await asyncio.sleep(0.05)
                        elapsed += 0.05
    except asyncio.CancelledError:
        stop_event.set()
        stop_speaking()
    except Exception as exc:
        logger.error("Chat auto-TTS worker error (%s)", type(exc).__name__)
    finally:
        async with _chat_tts_control_lock:
            is_latest = generation == _chat_tts_generation
            if is_latest:
                _chat_tts_active = False
                user_stopped = stop_event.is_set()
                resume_voice = _chat_tts_resume_voice_session and not user_stopped and not _voice_session_active
                resume_wake = _chat_tts_resume_wake_word and not user_stopped and not _voice_session_active
                prev_state = _chat_tts_prev_state
                _chat_tts_resume_voice_session = False
                _chat_tts_resume_wake_word = False
                _chat_tts_prev_state = None
                _chat_tts_task = None
                _chat_tts_stop_event = None

        if is_latest and not _voice_session_active:
            if resume_voice:
                await start_voice_session()
            elif resume_wake and is_wake_word_available():
                await start_wake_word_listener()
            elif prev_state in (RobotState.IDLE, RobotState.STOPPED):
                set_state(prev_state)
            else:
                set_state(RobotState.IDLE)


async def schedule_chat_tts(reply_text: str, language: str = "") -> bool:
    """Start background TTS for a text-chat reply, coordinating active voice & prior playback."""
    global _chat_tts_task, _chat_tts_stop_event, _chat_tts_generation, _chat_tts_resume_voice_session

    clean_reply = (reply_text or "").strip()
    if not clean_reply:
        return False

    async with _chat_tts_control_lock:
        _chat_tts_generation += 1
        generation = _chat_tts_generation
        if _voice_session_active:
            _chat_tts_resume_voice_session = True
        if _chat_tts_stop_event is not None:
            _chat_tts_stop_event.set()
        stop_speaking()

        stop_event = threading.Event()
        _chat_tts_stop_event = stop_event
        _chat_tts_task = asyncio.create_task(
            _chat_tts_worker(generation, clean_reply, stop_event, language=language)
        )
        return True


async def stop_chat_tts(return_to_standby: bool = True) -> dict[str, Any]:
    """Immediately stop any active or queued chat TTS playback and restore standby/idle."""
    global _chat_tts_task, _chat_tts_stop_event, _chat_tts_generation, _chat_tts_active
    global _chat_tts_resume_wake_word, _chat_tts_resume_voice_session, _chat_tts_prev_state

    async with _chat_tts_control_lock:
        _chat_tts_generation += 1
        if _chat_tts_stop_event is not None:
            _chat_tts_stop_event.set()
        stop_speaking()
        _chat_tts_active = False

        task = _chat_tts_task
        _chat_tts_task = None
        _chat_tts_stop_event = None
        resume_wake = _chat_tts_resume_wake_word or _chat_tts_resume_voice_session or _wake_word_active
        prev_state = _chat_tts_prev_state
        _chat_tts_resume_voice_session = False
        _chat_tts_resume_wake_word = False
        _chat_tts_prev_state = None

    if task is not None and task is not asyncio.current_task():
        await _await_task_quietly(task, timeout=1.5)

    if not _voice_session_active:
        if return_to_standby and resume_wake and is_wake_word_available():
            await start_wake_word_listener()
        elif get_state() == RobotState.SPEAKING:
            set_state(prev_state if prev_state in (RobotState.IDLE, RobotState.STOPPED) else RobotState.IDLE)

    return {
        "active": False,
        "state": get_state().value,
        "message": "Speech stopped.",
    }


async def handle_text_message(
    message: str,
    source: str = "text",
    auto_speak: bool = True,
) -> dict[str, str]:
    """Process a message cleanly: read memory under lock, call Gemini outside lock, queue DB & TTS."""
    cleaned_message = (message or "").strip()
    if not cleaned_message:
        return {
            "reply": "Please send a message so I can help.",
            "mood": "curious",
            "action": DEFAULT_ACTION,
        }

    total_started = time.perf_counter()
    try:
        # Ensure prior background writes are flushed before retrieving memory for consistency.
        await flush_pending_db_writes()

        async with _history_lock:
            await asyncio.to_thread(_ensure_memory_loaded_sync)
            history_snapshot = _build_history_snapshot()
            memory_context = await asyncio.to_thread(
                retrieve_memory_context,
                cleaned_message,
                _MAX_HISTORY_PAIRS * 2,
            )

        retrieval_ms = float(memory_context.get("retrieval_ms", 0.0))
        logger.info(
            "Memory retrieval completed in %.2f ms (facts=%d, archive=%d, summaries=%d)",
            retrieval_ms,
            len(memory_context.get("facts") or []),
            len(memory_context.get("archive_matches") or []),
            len(memory_context.get("session_summaries") or []),
        )

        # Do NOT hold _history_lock across external Gemini network latency.
        full_result = await asyncio.to_thread(
            generate_reply_with_memory,
            cleaned_message,
            history_snapshot,
            memory_context,
        )
        llm_ms = float(full_result.get("llm_ms", 0.0))

        public_result = {
            "reply": str(full_result["reply"]),
            "mood": str(full_result["mood"]),
            "action": str(full_result["action"]),
            "language": str(full_result.get("language") or ""),
        }

        if _is_successful_reply(public_result):
            reply_text = public_result["reply"].strip()
            mood_text = public_result["mood"]
            action_text = public_result["action"]
            reply_lang = public_result["language"]
            llm_updates = full_result.get("memory_updates") or []
            session_id = _current_session_id

            async with _history_lock:
                _conversation_history.append((cleaned_message, reply_text))

            if settings.cloud_mode:
                # In serverless/cloud mode, persist synchronously before the response finishes;
                # browser audio playback handles TTS via POST /tts.
                await asyncio.to_thread(
                    _persist_turn_and_memories_sync,
                    cleaned_message,
                    reply_text,
                    mood_text,
                    action_text,
                    source,
                    session_id,
                    llm_updates,
                    language=reply_lang,
                )
            else:
                # Queue SQLite persistence in the background so HTTP /chat returns immediately.
                _queue_background_persistence(
                    cleaned_message,
                    reply_text,
                    mood_text,
                    action_text,
                    source,
                    session_id,
                    llm_updates,
                    language=reply_lang,
                )

                # Speak text-chat replies asynchronously without delaying the chat response.
                if auto_speak and source == "text":
                    await schedule_chat_tts(reply_text, language=reply_lang)

        total_ms = round((time.perf_counter() - total_started) * 1000.0, 1)
        logger.info(
            "Total orchestrator response time: %.1f ms (retrieval=%.2f ms, llm=%.1f ms)",
            total_ms,
            retrieval_ms,
            llm_ms,
        )
        return public_result
    except Exception as exc:
        logger.error("Orchestrator failed to process message (%s)", type(exc).__name__)
        return {
            "reply": "Sorry, something went wrong while thinking of a reply.",
            "mood": DEFAULT_MOOD,
            "action": DEFAULT_ACTION,
        }


async def _cooldown_after_speech(stop_event: threading.Event, session_id: int) -> None:
    """Brief half-duplex pause after speaking so room echo fades before mic reopens."""
    elapsed = 0.0
    step = 0.05
    while elapsed < _POST_SPEECH_COOLDOWN_SECONDS:
        if stop_event.is_set() or session_id != _voice_session_id:
            return
        await asyncio.sleep(step)
        elapsed += step


async def _stop_wake_word_locked() -> asyncio.Task[None] | None:
    """Signal the wake-word listener to stop and return its task (caller holds _session_lock)."""
    global _wake_word_active, _wake_word_id, _wake_word_task, _wake_word_stop_event

    _wake_word_active = False
    _wake_word_id += 1
    if _wake_word_stop_event is not None:
        _wake_word_stop_event.set()
    task = _wake_word_task
    _wake_word_task = None
    _wake_word_stop_event = None
    return task


async def _await_task_quietly(task: asyncio.Task[None] | None, timeout: float = 1.5) -> None:
    """Wait briefly for a stopping background task to release its microphone stream."""
    if task and not task.done():
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for audio task to finish.")
        except Exception:
            pass


async def _wake_word_loop(wake_id: int, stop_event: threading.Event) -> None:
    """Run local Vosk wake-word detection during STANDBY without cloud calls."""
    global _wake_word_active

    try:
        while not stop_event.is_set() and wake_id == _wake_word_id:
            if _voice_session_active:
                break

            set_state(RobotState.STANDBY)
            result = await wait_for_wake_word(stop_event)

            if stop_event.is_set() or wake_id != _wake_word_id:
                break

            if result.get("detected"):
                logger.info("Wake word detected! Starting hands-free conversation.")
                _wake_word_active = False
                _push_voice_event(
                    "system_info",
                    text='ChatMover heard "ChatMover"! Listening...',
                    mood="happy",
                    action="nod",
                )
                asyncio.create_task(start_voice_session())
                return

            if not result.get("cancelled"):
                msg = str(result.get("message") or "")
                if msg:
                    logger.warning("Wake-word listener paused: %s", msg)
                    _push_voice_event("error", message=msg)
                break
    except asyncio.CancelledError:
        logger.info("Wake-word task cancelled.")
    finally:
        if wake_id == _wake_word_id:
            _wake_word_active = False


async def start_wake_word_listener() -> dict[str, Any]:
    """Start offline standby wake-word monitoring if no voice session is active."""
    global _wake_word_task, _wake_word_stop_event, _wake_word_active, _wake_word_id

    if settings.cloud_mode:
        set_state(RobotState.IDLE)
        return {
            "active": False,
            "state": get_state().value,
            "message": "Wake-word standby uses local microphone mode only; click Start Conversation in the browser.",
        }

    async with _session_lock:
        if _voice_session_active:
            return {
                "active": False,
                "state": get_state().value,
                "message": "Cannot start wake-word listener while conversation is active.",
            }

        if not is_wake_word_available():
            set_state(RobotState.IDLE)
            return {
                "active": False,
                "state": get_state().value,
                "message": "Offline Vosk wake-word model is not available.",
            }

        if _wake_word_active and _wake_word_task and not _wake_word_task.done():
            return {
                "active": True,
                "state": get_state().value,
                "message": "Wake-word listener is already active.",
            }

        _wake_word_id += 1
        wake_id = _wake_word_id
        stop_event = threading.Event()
        _wake_word_stop_event = stop_event
        _wake_word_active = True
        set_state(RobotState.STANDBY)
        _wake_word_task = asyncio.create_task(_wake_word_loop(wake_id, stop_event))

        return {
            "active": True,
            "state": get_state().value,
            "message": 'Wake-word monitoring active for "ChatMover".',
        }


async def stop_wake_word_listener() -> dict[str, Any]:
    """Stop offline wake-word monitoring and put the robot in STOPPED state."""
    async with _session_lock:
        task = await _stop_wake_word_locked()
        if not _voice_session_active:
            set_state(RobotState.STOPPED)

    await _await_task_quietly(task)
    return {
        "active": False,
        "state": get_state().value,
        "message": "Wake-word monitoring paused.",
    }


async def _voice_session_loop(session_id: int, stop_event: threading.Event) -> None:
    """Continuously run Listening -> Thinking -> Speaking -> Listening until stopped."""
    global _voice_session_active, _voice_session_task, _voice_stop_event
    resume_standby = True

    try:
        while not stop_event.is_set() and session_id == _voice_session_id:
            set_state(RobotState.LISTENING)
            stt_result = await listen_for_utterance(stop_event=stop_event)

            if stop_event.is_set() or session_id != _voice_session_id:
                break

            if not stt_result.get("success"):
                msg = str(stt_result.get("message") or "")
                if msg.startswith("Microphone error") or "API key" in msg:
                    _push_voice_event("error", message=msg)
                    resume_standby = False
                    break
                continue

            transcription = str(stt_result.get("transcription") or "").strip()
            if not transcription:
                continue

            if stop_event.is_set() or session_id != _voice_session_id:
                break

            _push_voice_event("user_voice", text=transcription)

            # Intercept standalone spoken 'No' locally before calling Gemini LLM.
            if is_voice_stop_command(transcription):
                logger.info("Voice stop command detected: '%s'. Returning to standby.", transcription)
                _voice_session_active = False
                stop_event.set()
                stop_speaking()
                set_state(RobotState.STANDBY)
                _push_voice_event(
                    "system_info",
                    text='Okay, stopping conversation. Say "ChatMover" when you need me.',
                    mood="sleepy",
                    action=DEFAULT_ACTION,
                )
                break

            set_state(RobotState.THINKING)

            ai_result = await handle_text_message(transcription, source="voice", auto_speak=False)
            if stop_event.is_set() or session_id != _voice_session_id:
                break

            reply = str(ai_result.get("reply") or "").strip()
            mood = str(ai_result.get("mood") or DEFAULT_MOOD)
            action = str(ai_result.get("action") or DEFAULT_ACTION)
            reply_lang = str(ai_result.get("language") or "")
            if not reply:
                continue

            async with _tts_playback_lock:
                if stop_event.is_set() or session_id != _voice_session_id:
                    break
                set_state(RobotState.SPEAKING)
                _push_voice_event("bot_voice", text=reply, mood=mood, action=action, language=reply_lang)
                tts_result = await _invoke_speak_text(
                    reply,
                    stop_event=stop_event,
                    language=reply_lang,
                )

            if stop_event.is_set() or session_id != _voice_session_id:
                break

            if not tts_result.get("success") and not tts_result.get("cancelled"):
                _push_voice_event(
                    "error",
                    message=str(tts_result.get("message") or "Speaker playback failed."),
                )

            await _cooldown_after_speech(stop_event, session_id)
    except asyncio.CancelledError:
        resume_standby = False
        logger.info("Voice session task cancelled.")
    except Exception as exc:
        logger.error("Voice session loop error (%s)", type(exc).__name__)
        if session_id == _voice_session_id:
            _push_voice_event("error", message=f"Voice conversation stopped ({type(exc).__name__}).")
    finally:
        should_resume_wake = False
        async with _session_lock:
            if session_id == _voice_session_id:
                _voice_session_active = False
                _voice_session_task = None
                _voice_stop_event = None
                should_resume_wake = resume_standby and is_wake_word_available()
                if not should_resume_wake:
                    set_state(RobotState.STOPPED)

        if should_resume_wake:
            # Yield briefly so PortAudio fully closes the STT input stream before Vosk opens.
            await asyncio.sleep(0.05)
            await start_wake_word_listener()


async def start_voice_session() -> dict[str, Any]:
    """Start a continuous hands-free voice session, stopping chat TTS & wake word first."""
    global _voice_session_task, _voice_stop_event, _voice_session_active, _voice_session_id
    global _current_session_id

    await stop_chat_tts(return_to_standby=False)

    wake_task: asyncio.Task[None] | None = None
    async with _session_lock:
        if _voice_session_active and _voice_session_task and not _voice_session_task.done():
            return {
                "active": True,
                "state": get_state().value,
                "message": "Voice conversation is already active.",
                "latest_event_id": get_latest_event_id(),
            }
        wake_task = await _stop_wake_word_locked()

    await _await_task_quietly(wake_task)

    async with _session_lock:
        if _voice_session_active and _voice_session_task and not _voice_session_task.done():
            return {
                "active": True,
                "state": get_state().value,
                "message": "Voice conversation is already active.",
                "latest_event_id": get_latest_event_id(),
            }

        _voice_session_id += 1
        _current_session_id = f"voice_{uuid.uuid4().hex[:12]}"
        session_id = _voice_session_id
        stop_event = threading.Event()
        _voice_stop_event = stop_event
        _voice_session_active = True
        set_state(RobotState.LISTENING)
        _voice_session_task = asyncio.create_task(_voice_session_loop(session_id, stop_event))

        return {
            "active": True,
            "state": get_state().value,
            "message": "Continuous voice conversation started.",
            "latest_event_id": get_latest_event_id(),
        }


async def stop_voice_session(return_to_standby: bool = True) -> dict[str, Any]:
    """Immediately stop active voice session or chat TTS and optionally return to standby."""
    global _voice_session_task, _voice_stop_event, _voice_session_active, _voice_session_id

    await stop_chat_tts(return_to_standby=False)

    async with _session_lock:
        _voice_session_active = False
        _voice_session_id += 1
        if _voice_stop_event is not None:
            _voice_stop_event.set()
        stop_speaking()

        task = _voice_session_task
        _voice_session_task = None
        _voice_stop_event = None
        set_state(RobotState.STANDBY if (return_to_standby and is_wake_word_available()) else RobotState.STOPPED)

    await _await_task_quietly(task, timeout=1.0)

    if return_to_standby and is_wake_word_available():
        await start_wake_word_listener()

    return {
        "active": False,
        "state": get_state().value,
        "message": "Returned to standby." if get_state() == RobotState.STANDBY else "Voice conversation stopped.",
        "latest_event_id": get_latest_event_id(),
    }


async def shutdown_audio_sessions() -> None:
    """Cleanly stop chat TTS, voice/wake-word audio, and flush pending DB writes on shutdown."""
    global _voice_session_task, _voice_stop_event, _voice_session_active, _voice_session_id

    await stop_chat_tts(return_to_standby=False)

    async with _session_lock:
        _voice_session_active = False
        _voice_session_id += 1
        if _voice_stop_event is not None:
            _voice_stop_event.set()
        stop_speaking()
        voice_task = _voice_session_task
        _voice_session_task = None
        _voice_stop_event = None
        wake_task = await _stop_wake_word_locked()
        set_state(RobotState.STOPPED)

    await _await_task_quietly(voice_task, timeout=1.0)
    await _await_task_quietly(wake_task, timeout=1.0)
    await flush_pending_db_writes()
