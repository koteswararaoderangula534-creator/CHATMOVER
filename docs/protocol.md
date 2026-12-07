# ChatMover — Communication & API Protocol

> **Current Implementation Status:** The Python FastAPI HTTP endpoints below are **implemented and active** for PC/browser interaction. **ESP32 hardware firmware integration is not implemented yet**—the WebSocket protocol section below defines the interface prepared for Stages 4–8 when ESP32 hardware is connected.

---

## 1. Currently Implemented HTTP REST API

Base URL (local): `http://127.0.0.1:8000` (or `http://<PC_LAN_IP>:8000` over Wi-Fi)

### `GET /health`
Verifies backend availability.
```json
{
  "status": "ok",
  "app": "ChatMover",
  "environment": "development"
}
```

### `GET /status?after_id=0`
Returns current robot operating state, wake-word monitoring status, and new live voice events.
```json
{
  "state": "standby",
  "voice_active": false,
  "wake_word_active": true,
  "wake_word_available": true,
  "wake_word_phrase": "hey buddy",
  "events": [],
  "latest_event_id": 0
}
```
Possible `state` values: `"idle"`, `"standby"`, `"listening"`, `"thinking"`, `"speaking"`, `"stopped"`.

### `POST /chat`
Send a text message (supports English, Telugu, and Tenglish) to ChatMover and receive a structured companion response.
- **Request:** `{"message": "Explain loops in Python"}`
- **Response:** `{"reply": "...", "mood": "happy", "action": "nod"}`
  - Allowed `mood`: `neutral`, `happy`, `curious`, `thinking`, `surprised`, `sleepy`
  - Allowed `action`: `none`, `wiggle`, `nod`

### `POST /voice/start` & `POST /voice/stop`
- `POST /voice/start`: Pauses offline wake-word monitoring cleanly and starts continuous VAD hands-free voice conversation.
- `POST /voice/stop`: Interrupts active microphone/speaker playback immediately and returns to standby wake-word monitoring.

### `POST /wake-word/start` & `POST /wake-word/stop`
- Controls the local offline Vosk wake-word listener (`"Hey Buddy"`).

### `GET /history?limit=20` & `POST /history/clear`
- `GET /history`: Returns persisted conversation messages from local SQLite (`data/companion_memory.db`).
- `POST /history/clear`: Clears both short-term RAM context and SQLite history.

---

## 2. Planned ESP32 Wi-Fi WebSocket Interface (Future Hardware Stages)

When ESP32 hardware is integrated (`firmware/mini_ai_companion/` and `backend/api/websocket.py`), the ESP32 will maintain a persistent WebSocket connection at:

`ws://<PC_LAN_IP>:8000/ws/esp32`

### JSON Text Frames (Control & Telemetry)

**Backend -> ESP32 (OLED Eyes, Motors & State):**
```json
{
  "type": "companion_response",
  "state": "speaking",
  "mood": "happy",
  "action": "nod",
  "reply": "..."
}
```
```json
{
  "type": "state",
  "state": "standby",
  "mood": "sleepy"
}
```
```json
{
  "type": "motor",
  "action": "wiggle",
  "duration_ms": 600
}
```

**ESP32 -> Backend (Events & Status):**
```json
{
  "type": "wake_word",
  "phrase": "hey buddy"
}
```
```json
{
  "type": "utterance_end"
}
```

### Binary Frames (Audio Streaming)
- **ESP32 -> Backend (I2S Microphone):** 16,000 Hz, mono, 16-bit signed little-endian PCM (`int16`).
- **Backend -> ESP32 (I2S Speaker):** Converted PCM audio chunks matching ESP32 speaker rate (16,000 Hz mono `int16`), preceded/followed by `"speaking"` and `"listening"`/`"standby"` state frames so the ESP32 mutes its mic during playback.
