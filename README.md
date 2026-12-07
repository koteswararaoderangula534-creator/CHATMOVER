# ChatMover — Your Personal AI Companion

**ChatMover** is a Wi-Fi-enabled personal AI companion robot powered by an **ESP32** (robot body) and a **Python + FastAPI** backend (AI brain in the `ROBOT/` workspace) using the **Google Gemini API**.

## Approved Technology Stack

- **Backend:** Python + FastAPI
- **Online AI:** Google Gemini API
- **Communication:** Wi-Fi + WebSockets
- **ESP32 Firmware:** Arduino IDE (`.ino` sketch)
- **Workspace:** VS Code / Antigravity

## Project Structure

```text
ROBOT/
├── README.md                 # Project overview and setup notes
├── .gitignore                # Files excluded from version control (secrets, venv, builds)
├── .env.example              # Template for backend environment variables
├── backend/                  # Python + FastAPI AI backend
│   ├── requirements.txt      # Backend Python dependencies
│   ├── main.py               # FastAPI application entry point
│   ├── config/               # Settings and robot personality configuration
│   ├── api/                  # HTTP routes and WebSocket endpoints
│   ├── core/                 # Conversation orchestration and robot state
│   ├── services/             # Integrations (Gemini LLM, STT, TTS)
│   └── utils/                # Logging and audio helper utilities
├── firmware/                 # ESP32 Arduino IDE sketches
│   └── mini_ai_companion/    # Main Arduino sketch folder (matches .ino filename)
├── simulator/                # PC-based client for testing without hardware
├── tests/                    # Automated tests
└── docs/                     # Architecture, protocol, and wiring documentation
```

## Development Stages

- **Stage 1 (Current):** Project folder structure and configuration files.
- **Stage 2:** Text-based Gemini AI brain on PC.
- **Stage 3:** Voice pipeline on PC (Speech-to-Text & Text-to-Speech).
- **Stage 4:** WebSocket server & message protocol.
- **Stage 5:** ESP32 Wi-Fi & WebSocket connection.
- **Stage 6:** Animated OLED eyes.
- **Stage 7:** DC motor movement & safety timeouts.
- **Stage 8:** ESP32 microphone & speaker audio streaming.
- **Stage 9:** Battery power & full integration.
