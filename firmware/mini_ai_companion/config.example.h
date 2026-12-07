/*
 * Copy this file to "config.h" inside firmware/mini_ai_companion/
 * before flashing the ESP32 in Stage 5+.
 * Never commit your real "config.h" (it is ignored by .gitignore).
 */

#ifndef CONFIG_H
#define CONFIG_H

// --- Wi-Fi Credentials (Stage 5) ---
#define WIFI_SSID     "YOUR_WIFI_NAME"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"

// --- Python FastAPI Backend Address (Stage 5) ---
#define SERVER_HOST   "192.168.1.100"
#define SERVER_PORT   8000

// --- Hardware Pin Placeholders (Stages 6-8) ---
// OLED I2C pins, DC motor driver pins, and I2S mic/speaker pins
// will be defined here when those hardware stages begin.

#endif // CONFIG_H
