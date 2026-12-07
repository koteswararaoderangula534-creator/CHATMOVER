"""HTTP routes for health checks, live status, chat, voice control, wake word, and memory management."""

import base64
import binascii
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from backend.config.settings import settings
from backend.core.orchestrator import (
    clear_conversation_history,
    correct_long_term_memory,
    get_latest_event_id,
    get_saved_conversation_messages,
    get_voice_events,
    handle_text_message,
    is_chat_tts_active,
    is_voice_session_active,
    is_voice_stop_command,
    is_wake_word_active,
    list_long_term_memories,
    remove_long_term_memory,
    search_conversation_history,
    start_voice_session,
    start_wake_word_listener,
    stop_chat_tts,
    stop_voice_session,
    stop_wake_word_listener,
)
from backend.core.state import get_state
from backend.services.stt_service import transcribe_audio_bytes
from backend.services.tts_service import synthesize_speech_bytes
from backend.services.wake_word_service import is_wake_word_available
from backend.utils.logger import get_logger

_MAX_STT_AUDIO_BYTES: int = 4 * 1024 * 1024  # 4 MB decoded ceiling under Vercel's 4.5 MB request limit

logger = get_logger(__name__)
router = APIRouter()


class StatusResponse(BaseModel):
    """Structured JSON output returned by GET /status."""

    state: str
    cloud_mode: bool = False
    voice_active: bool
    chat_tts_active: bool
    wake_word_active: bool
    wake_word_available: bool
    wake_word_phrase: str
    events: list[dict[str, Any]]
    latest_event_id: int


class ChatRequest(BaseModel):
    """Expected JSON input body for POST /chat."""

    message: str = Field(..., description="The user's message to the robot.")
    speak: bool = Field(
        default=True,
        description="Whether to automatically speak the generated reply aloud via TTS.",
    )
    source: str = Field(
        default="text",
        description="Message origin ('text' or 'voice').",
    )


class TTSRequest(BaseModel):
    """Expected JSON input body for POST /tts (browser audio synthesis)."""

    text: str = Field(..., description="Reply text to synthesize as MP3 speech.")
    language: str | None = Field(default=None, description="Optional BCP-47/ISO language hint.")
    voice: str | None = Field(default=None, description="Optional explicit edge-tts voice name.")


class STTRequest(BaseModel):
    """Expected JSON input body for POST /stt (browser microphone audio upload)."""

    audio_base64: str = Field(..., description="Base64-encoded audio captured in the browser.")
    mime_type: str = Field(default="audio/webm", description="MIME type of the recorded audio.")


class ChatResponse(BaseModel):
    """Structured JSON output returned by POST /chat."""

    reply: str
    mood: str
    action: str
    language: str = ""


class VoiceSessionResponse(BaseModel):
    """Structured JSON output returned by /voice/start and /voice/stop."""

    active: bool
    state: str
    message: str
    latest_event_id: int


class WakeWordResponse(BaseModel):
    """Structured JSON output returned by /wake-word/start and /wake-word/stop."""

    active: bool
    state: str
    message: str


class ClearHistoryRequest(BaseModel):
    """Confirmation payload required to clear stored conversation or personal memory."""

    confirm: bool = Field(default=False, description="Must be true to confirm deletion.")
    scope: str = Field(default="all", description="One of: archive, facts, all.")


class UpdateMemoryRequest(BaseModel):
    """Payload to update or correct a stored long-term memory."""

    content: str = Field(..., description="Corrected factual memory text.")
    category: str | None = Field(default=None, description="Optional updated memory category.")


@router.get("/health")
def health_check() -> dict[str, str]:
    """Simple endpoint to verify the FastAPI backend is running."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.app_env,
    }


@router.get("/status", response_model=StatusResponse)
def robot_status(after_id: int = Query(default=0, ge=0)) -> StatusResponse:
    """Return robot state, cloud-mode flag, voice/wake-word flags, and new voice events."""
    return StatusResponse(
        state=get_state().value,
        cloud_mode=settings.cloud_mode,
        voice_active=is_voice_session_active(),
        chat_tts_active=is_chat_tts_active(),
        wake_word_active=is_wake_word_active(),
        wake_word_available=is_wake_word_available(),
        wake_word_phrase=settings.wake_word_phrase,
        events=get_voice_events(after_id=after_id),
        latest_event_id=get_latest_event_id(),
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a message to ChatMover and return its reply, mood, and action."""
    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    clean_source = "voice" if (request.source or "").strip().lower() == "voice" else "text"

    try:
        result = await handle_text_message(
            user_message,
            source=clean_source,
            auto_speak=request.speak,
        )
        return ChatResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Unexpected error in /chat endpoint (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to process chat message.",
        ) from exc


@router.post("/tts")
async def synthesize_tts(request: TTSRequest) -> Response:
    """Synthesize MP3 speech bytes for browser playback in cloud/web mode."""
    clean_text = request.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    result = await synthesize_speech_bytes(
        text=clean_text,
        voice=request.voice,
        language=request.language,
    )
    if not result.get("success") or not result.get("audio_bytes"):
        raise HTTPException(
            status_code=502,
            detail=str(result.get("message") or "Text-to-speech synthesis failed."),
        )

    return Response(
        content=bytes(result["audio_bytes"]),
        media_type=str(result.get("media_type") or "audio/mpeg"),
        headers={
            "Cache-Control": "no-store",
            "X-TTS-Voice": str(result.get("voice") or ""),
            "X-TTS-Language": str(result.get("language") or ""),
        },
    )


@router.post("/stt")
async def transcribe_browser_audio(request: STTRequest) -> dict[str, Any]:
    """Transcribe browser-recorded microphone audio via Gemini STT."""
    raw_b64 = (request.audio_base64 or "").strip()
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    if not raw_b64:
        raise HTTPException(status_code=400, detail="Audio payload cannot be empty.")

    try:
        audio_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 audio payload.") from exc

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio payload cannot be empty.")
    if len(audio_bytes) > _MAX_STT_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio recording exceeds maximum allowed size.")

    result = await transcribe_audio_bytes(audio_bytes, mime_type=request.mime_type)
    transcription = str(result.get("transcription") or "").strip()
    return {
        "success": bool(result.get("success")),
        "transcription": transcription,
        "is_stop_command": is_voice_stop_command(transcription) if transcription else False,
        "message": str(result.get("message") or ""),
    }


@router.post("/voice/start", response_model=VoiceSessionResponse)
async def voice_start() -> VoiceSessionResponse:
    """Start a continuous hands-free voice conversation session (local mode)."""
    if settings.cloud_mode:
        return VoiceSessionResponse(
            active=False,
            state=get_state().value,
            message="Cloud mode uses browser microphone capture.",
            latest_event_id=get_latest_event_id(),
        )
    try:
        result = await start_voice_session()
        return VoiceSessionResponse(**result)
    except Exception as exc:
        logger.error("Failed to start voice session (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to start voice conversation.",
        ) from exc


@router.post("/voice/stop", response_model=VoiceSessionResponse)
async def voice_stop() -> VoiceSessionResponse:
    """Stop the active continuous voice session and return to standby wake-word detection."""
    if settings.cloud_mode:
        return VoiceSessionResponse(
            active=False,
            state=get_state().value,
            message="Cloud voice session stopped.",
            latest_event_id=get_latest_event_id(),
        )
    try:
        result = await stop_voice_session(return_to_standby=True)
        return VoiceSessionResponse(**result)
    except Exception as exc:
        logger.error("Failed to stop voice session (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to stop voice conversation.",
        ) from exc


@router.post("/tts/stop")
async def tts_stop() -> dict[str, Any]:
    """Immediately stop active chat TTS playback and restore standby/idle state."""
    if settings.cloud_mode:
        return {"active": False, "state": get_state().value, "message": "Speech stopped."}
    try:
        return await stop_chat_tts(return_to_standby=True)
    except Exception as exc:
        logger.error("Failed to stop TTS playback (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to stop speech playback.",
        ) from exc


@router.post("/wake-word/start", response_model=WakeWordResponse)
async def wake_word_start() -> WakeWordResponse:
    """Enable offline standby wake-word monitoring ('ChatMover')."""
    try:
        result = await start_wake_word_listener()
        return WakeWordResponse(**result)
    except Exception as exc:
        logger.error("Failed to start wake-word listener (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to start wake-word listener.",
        ) from exc


@router.post("/wake-word/stop", response_model=WakeWordResponse)
async def wake_word_stop() -> WakeWordResponse:
    """Pause offline wake-word monitoring (total microphone off)."""
    try:
        result = await stop_wake_word_listener()
        return WakeWordResponse(**result)
    except Exception as exc:
        logger.error("Failed to stop wake-word listener (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to pause wake-word listener.",
        ) from exc


@router.get("/history")
async def history_list(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    """Return recent saved conversation messages from local SQLite."""
    messages = await get_saved_conversation_messages(limit=limit)
    return {"messages": messages}


@router.get("/history/search")
async def history_search(
    q: str = Query(..., min_length=1, description="Search keywords in English or Telugu."),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict[str, Any]:
    """Search historical conversations using SQLite FTS5."""
    matches = await search_conversation_history(query=q, limit=limit)
    return {"query": q, "matches": matches}


@router.post("/history/clear")
async def history_clear(
    request: ClearHistoryRequest = Body(default_factory=ClearHistoryRequest),
) -> dict[str, Any]:
    """Clear selected SQLite memory only when explicit confirmation is provided."""
    if not request.confirm:
        raise HTTPException(
            status_code=400,
            detail="Explicit confirmation (confirm=true) is required to clear memory.",
        )

    clean_scope = request.scope.strip().lower()
    if clean_scope not in ("archive", "facts", "all"):
        raise HTTPException(
            status_code=400,
            detail="Invalid scope. Choose one of: archive, facts, all.",
        )

    cleared = await clear_conversation_history(scope=clean_scope, confirm=True)
    if not cleared:
        raise HTTPException(status_code=500, detail="Failed to clear memory.")
    return {"cleared": True, "scope": clean_scope, "message": "Selected memory cleared."}


@router.get("/memories")
async def memories_list(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
    """Return stored long-term personal memories for review or editing."""
    memories = await list_long_term_memories(limit=limit)
    return {"memories": memories}


@router.put("/memories/{memory_id}")
async def memory_update(memory_id: int, request: UpdateMemoryRequest) -> dict[str, Any]:
    """Update or correct an existing long-term memory entry."""
    clean_content = request.content.strip()
    if not clean_content:
        raise HTTPException(status_code=400, detail="Memory content cannot be empty.")

    updated = await correct_long_term_memory(
        memory_id=memory_id,
        content=clean_content,
        category=request.category,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Memory entry not found or invalid.")
    return {"updated": True, "id": memory_id}


@router.delete("/memories/{memory_id}")
async def memory_delete(memory_id: int) -> dict[str, Any]:
    """Delete a specific long-term memory entry."""
    deleted = await remove_long_term_memory(memory_id=memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory entry not found.")
    return {"deleted": True, "id": memory_id}
