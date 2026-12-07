# Architecture Overview — ChatMover — Your Personal AI Companion

## High-Level Design

The system uses a **Body + Brain** split over Wi-Fi:

1. **ESP32 (Body — Arduino IDE):**
   - Controls hardware directly: OLED eyes, microphone, mini speaker, and two DC motors.
   - Connects to the Python backend over Wi-Fi using WebSockets.
2. **Python + FastAPI (Brain — PC/Laptop):**
   - Receives user voice/events from the ESP32.
   - Runs Speech-to-Text (STT), calls the **Google Gemini API** for intelligence and personality, and runs Text-to-Speech (TTS).
   - Sends back spoken audio, eye expression commands, and optional motor actions.

## Status

- **Current Stage:** Stage 1 (Folder skeleton and configuration files only).
