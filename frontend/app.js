const STATE_LABELS = {
  idle: "Idle",
  standby: "Sleeping / Standby",
  listening: "Listening...",
  thinking: "Thinking...",
  speaking: "Speaking...",
  stopped: "Stopped",
};

const STATE_DESCRIPTIONS = {
  idle: "ChatMover is ready whenever you want to talk or ask a study question.",
  standby: "Sleeping / Standby. Say \"ChatMover\" to wake me up, or press Start Conversation.",
  listening: "ChatMover is listening... speak in Telugu, English, Hindi, Tamil, or any language (say \"No\" to sleep).",
  thinking: "ChatMover is thinking about what you said...",
  speaking: "ChatMover is speaking the answer through your speakers...",
  stopped: "Voice & wake-word paused. Press Start Conversation or Enable Wake Word anytime.",
};

const ALLOWED_MOODS = ["neutral", "happy", "curious", "thinking", "surprised", "sleepy"];

const robotHead = document.getElementById("robot-head");
const statusBadge = document.getElementById("status-badge");
const statusDescription = document.getElementById("status-description");
const connectionBadge = document.getElementById("connection-badge");
const wakeWordBadge = document.getElementById("wake-word-badge");
const moodLabel = document.getElementById("mood-label");
const actionLabel = document.getElementById("action-label");

const startVoiceBtn = document.getElementById("start-voice-btn");
const stopVoiceBtn = document.getElementById("stop-voice-btn");
const stopVoiceLabel = document.getElementById("stop-voice-label");
const wakeToggleBtn = document.getElementById("wake-toggle-btn");
const wakeToggleLabel = document.getElementById("wake-toggle-label");
const autoSpeakToggle = document.getElementById("auto-speak-toggle");
const clearHistoryBtn = document.getElementById("clear-history-btn");
const toggleMemoryBtn = document.getElementById("toggle-memory-btn");
const memoryDrawer = document.getElementById("memory-drawer");
const memorySearchForm = document.getElementById("memory-search-form");
const memorySearchInput = document.getElementById("memory-search-input");
const memoryDrawerResults = document.getElementById("memory-drawer-results");

const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendButton = document.getElementById("send-button");
const promptChips = document.querySelectorAll(".prompt-chip");

let isCloudMode = false;
let voiceSessionActive = false;
let chatTtsActive = false;
let wakeWordActive = false;
let wakeWordAvailable = false;
let isTextRequestActive = false;
let autoSpeakEnabled = localStorage.getItem("mini_companion_auto_speak") !== "false";
let fastPollTimer = null;
let lastEventId = 0;

// Browser-side audio state (used when running in cloud / Vercel mode)
let browserVoiceActive = false;
let browserTtsActive = false;
let browserVoiceRunId = 0;
let browserMicStream = null;
let browserAudioCtx = null;
let browserRecorder = null;
let browserAudioPlayer = null;
let browserAudioObjectUrl = null;
let browserTtsResolve = null;

if (autoSpeakToggle) {
  autoSpeakToggle.checked = autoSpeakEnabled;
}

function applyRobotState(rawState) {
  const state = STATE_LABELS[rawState] ? rawState : "idle";
  document.body.dataset.state = state;
  robotHead.dataset.state = state;
  statusBadge.dataset.state = state;
  statusBadge.textContent = STATE_LABELS[state];
  if (isCloudMode && state === "idle") {
    statusDescription.textContent =
      "Cloud Mode ready. Press Start Conversation to talk in any language, or type below.";
  } else if (isCloudMode && state === "listening") {
    statusDescription.textContent =
      "ChatMover is listening via your browser microphone... speak naturally (say \"No\" to stop).";
  } else if (isCloudMode && state === "speaking") {
    statusDescription.textContent = "ChatMover is speaking the answer in your browser...";
  } else {
    statusDescription.textContent = STATE_DESCRIPTIONS[state];
  }
}

function applyMoodAndAction(mood, action) {
  const safeMood = ALLOWED_MOODS.includes(mood) ? mood : "neutral";
  const safeAction = action === "nod" || action === "wiggle" ? action : "none";

  ALLOWED_MOODS.forEach((m) => robotHead.classList.remove(`mood-${m}`));
  robotHead.classList.add(`mood-${safeMood}`);
  moodLabel.textContent = safeMood;
  actionLabel.textContent = safeAction;

  robotHead.classList.remove("action-nod", "action-wiggle");
  if (safeAction === "nod" || safeAction === "wiggle") {
    void robotHead.offsetWidth;
    robotHead.classList.add(`action-${safeAction}`);
    setTimeout(() => {
      robotHead.classList.remove("action-nod", "action-wiggle");
    }, 1400);
  }
}

function syncVoiceButtons(active, speakingActive = chatTtsActive) {
  voiceSessionActive = Boolean(active) || browserVoiceActive;
  chatTtsActive = Boolean(speakingActive) || browserTtsActive;
  startVoiceBtn.disabled = voiceSessionActive || isTextRequestActive;
  stopVoiceBtn.disabled = !(voiceSessionActive || chatTtsActive);
  if (stopVoiceLabel) {
    stopVoiceLabel.textContent = !voiceSessionActive && chatTtsActive ? "Stop Speaking" : "Stop Conversation";
  }
  wakeToggleBtn.disabled = isCloudMode || voiceSessionActive || chatTtsActive || !wakeWordAvailable;
}

function syncWakeWordUI(active, available, phrase = "ChatMover") {
  wakeWordActive = Boolean(active);
  wakeWordAvailable = Boolean(available);
  const displayPhrase = phrase
    .split(" ")
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ""))
    .join(" ");

  if (isCloudMode) {
    wakeWordBadge.textContent = "Cloud Voice: Browser Mic";
    wakeWordBadge.className = "pill pill-wake";
    wakeToggleBtn.hidden = true;
    wakeToggleBtn.disabled = true;
    return;
  }

  wakeToggleBtn.hidden = false;
  if (!wakeWordAvailable) {
    wakeWordBadge.textContent = "Wake Word: Unavailable";
    wakeWordBadge.className = "pill pill-muted";
    wakeToggleLabel.textContent = "Wake Word Unavailable";
  } else if (wakeWordActive) {
    wakeWordBadge.textContent = `Wake Word: "${displayPhrase}" Active`;
    wakeWordBadge.className = "pill pill-wake";
    wakeToggleLabel.textContent = "Pause Wake Word";
  } else if (voiceSessionActive) {
    wakeWordBadge.textContent = "Wake Word: Conversation Active";
    wakeWordBadge.className = "pill pill-muted";
    wakeToggleLabel.textContent = "Pause Wake Word";
  } else {
    wakeWordBadge.textContent = "Wake Word: Paused";
    wakeWordBadge.className = "pill pill-muted";
    wakeToggleLabel.textContent = "Enable Wake Word";
  }

  wakeToggleBtn.disabled = voiceSessionActive || !wakeWordAvailable;
}

function setTextControlsBusy(busy) {
  isTextRequestActive = busy;
  chatInput.disabled = busy;
  sendButton.disabled = busy;
  promptChips.forEach((chip) => {
    chip.disabled = busy;
  });
  startVoiceBtn.disabled = voiceSessionActive || busy;
}

function addMessage(sender, text, { type = "bot", tag = "" } = {}) {
  const card = document.createElement("div");
  if (type === "error") {
    card.className = "message message-error";
    card.textContent = text;
  } else if (type === "info") {
    card.className = "message message-info";
    card.textContent = text;
  } else {
    card.className = `message ${type === "user" ? "message-user" : "message-bot"}`;

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const senderEl = document.createElement("span");
    senderEl.className = "sender";
    senderEl.textContent = sender;
    meta.appendChild(senderEl);

    if (tag) {
      const tagEl = document.createElement("span");
      tagEl.className = "tag";
      tagEl.textContent = tag;
      meta.appendChild(tagEl);
    }

    const body = document.createElement("p");
    body.className = "message-text";
    body.textContent = text;

    card.appendChild(meta);
    card.appendChild(body);
  }

  chatMessages.appendChild(card);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function setConnectionStatus(online) {
  if (online) {
    connectionBadge.textContent = "Server Online";
    connectionBadge.className = "pill pill-online";
  } else {
    connectionBadge.textContent = "Server Offline";
    connectionBadge.className = "pill pill-offline";
  }
}

function handleVoiceEvents(events) {
  if (!Array.isArray(events) || events.length === 0) return;

  events.forEach((event) => {
    if (typeof event.id === "number" && event.id > lastEventId) {
      lastEventId = event.id;
    }

    if (event.type === "user_voice" && event.text) {
      addMessage("You (Voice)", event.text, { type: "user", tag: "mic" });
    } else if (event.type === "bot_voice" && event.text) {
      addMessage("ChatMover", event.text, {
        type: "bot",
        tag: event.mood || "neutral",
      });
      applyMoodAndAction(event.mood, event.action);
    } else if (event.type === "system_info" && event.text) {
      addMessage("System", event.text, { type: "info" });
      applyMoodAndAction(event.mood || "neutral", event.action || "none");
    } else if (event.type === "error" && event.message) {
      addMessage("System", event.message, { type: "error" });
    }
  });
}

function startFastStatusPolling() {
  stopFastStatusPolling();
  fastPollTimer = setInterval(fetchRobotStatus, 220);
}

function stopFastStatusPolling() {
  if (fastPollTimer !== null) {
    clearInterval(fastPollTimer);
    fastPollTimer = null;
  }
}

async function fetchRobotStatus() {
  try {
    const response = await fetch(`/status?after_id=${lastEventId}`, { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    setConnectionStatus(true);
    isCloudMode = Boolean(data.cloud_mode);

    if (typeof data.latest_event_id === "number" && lastEventId === 0) {
      if (!data.voice_active) {
        lastEventId = data.latest_event_id;
      }
    }

    handleVoiceEvents(data.events);

    if (!isCloudMode && typeof data.voice_active === "boolean") {
      const speakingNow = Boolean(data.chat_tts_active || data.state === "speaking");
      syncVoiceButtons(data.voice_active, speakingNow);
      if ((data.voice_active || speakingNow) && fastPollTimer === null) {
        startFastStatusPolling();
      } else if (!data.voice_active && !speakingNow && fastPollTimer !== null) {
        stopFastStatusPolling();
      }
    } else if (isCloudMode) {
      stopFastStatusPolling();
      syncVoiceButtons(browserVoiceActive, browserTtsActive);
    }

    syncWakeWordUI(data.wake_word_active, data.wake_word_available, data.wake_word_phrase);

    if (data && data.state && !isTextRequestActive && !browserVoiceActive && !browserTtsActive) {
      applyRobotState(isCloudMode && data.state === "standby" ? "idle" : data.state);
    }
  } catch {
    setConnectionStatus(false);
  }
}

async function loadSavedHistory() {
  try {
    const response = await fetch("/history?limit=12", { cache: "no-store" });
    if (!response.ok) return;
    const data = await response.json();
    const messages = Array.isArray(data.messages) ? data.messages : [];
    if (messages.length === 0) return;

    chatMessages.innerHTML = "";
    messages.forEach((msg) => {
      if (msg.role === "user") {
        const sender = msg.source === "voice" ? "You (Voice)" : "You";
        addMessage(sender, msg.text, { type: "user", tag: msg.source || "saved" });
      } else {
        addMessage("ChatMover", msg.text, {
          type: "bot",
          tag: msg.mood || "neutral",
        });
      }
    });
  } catch {
    // Keep default greeting if history check fails.
  }
}

function stopBrowserTTS() {
  if (browserAudioPlayer) {
    try {
      browserAudioPlayer.onended = null;
      browserAudioPlayer.onerror = null;
      browserAudioPlayer.pause();
      browserAudioPlayer.src = "";
    } catch {
      // Ignore cleanup errors.
    }
    browserAudioPlayer = null;
  }
  if (browserAudioObjectUrl) {
    URL.revokeObjectURL(browserAudioObjectUrl);
    browserAudioObjectUrl = null;
  }
  if ("speechSynthesis" in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore Web Speech cancel errors.
    }
  }
  browserTtsActive = false;
  if (browserTtsResolve) {
    const resolve = browserTtsResolve;
    browserTtsResolve = null;
    resolve();
  }
  syncVoiceButtons(browserVoiceActive, false);
  if (!browserVoiceActive && !isTextRequestActive) {
    applyRobotState("idle");
  }
}

function speakWithWebSpeechFallback(text, language = "") {
  return new Promise((resolve) => {
    if (!("speechSynthesis" in window) || !text) {
      resolve();
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      if (language) {
        utterance.lang = language;
      }
      browserTtsResolve = resolve;
      utterance.onend = () => {
        if (browserTtsResolve === resolve) browserTtsResolve = null;
        resolve();
      };
      utterance.onerror = () => {
        if (browserTtsResolve === resolve) browserTtsResolve = null;
        resolve();
      };
      window.speechSynthesis.speak(utterance);
    } catch {
      resolve();
    }
  });
}

async function playBrowserTTS(text, language = "") {
  const cleanText = (text || "").trim();
  if (!cleanText) return;

  stopBrowserTTS();
  browserTtsActive = true;
  syncVoiceButtons(browserVoiceActive, true);
  applyRobotState("speaking");

  try {
    const response = await fetch("/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: cleanText, language: language || null }),
    });
    if (!browserTtsActive) return;

    if (!response.ok) {
      throw new Error(`TTS HTTP ${response.status}`);
    }

    const audioBlob = await response.blob();
    if (!browserTtsActive) return;

    const objectUrl = URL.createObjectURL(audioBlob);
    browserAudioObjectUrl = objectUrl;
    const player = new Audio(objectUrl);
    browserAudioPlayer = player;

    await new Promise((resolve, reject) => {
      browserTtsResolve = resolve;
      player.onended = () => {
        if (browserTtsResolve === resolve) browserTtsResolve = null;
        resolve();
      };
      player.onerror = () => {
        if (browserTtsResolve === resolve) browserTtsResolve = null;
        reject(new Error("Audio element playback error."));
      };
      const playPromise = player.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch((err) => {
          if (browserTtsResolve === resolve) browserTtsResolve = null;
          reject(err);
        });
      }
    });
  } catch {
    if (browserTtsActive) {
      await speakWithWebSpeechFallback(cleanText, language);
    }
  } finally {
    if (browserAudioPlayer) {
      browserAudioPlayer = null;
    }
    if (browserAudioObjectUrl) {
      URL.revokeObjectURL(browserAudioObjectUrl);
      browserAudioObjectUrl = null;
    }
    browserTtsActive = false;
    browserTtsResolve = null;
    syncVoiceButtons(browserVoiceActive, false);
    if (!browserVoiceActive && !isTextRequestActive) {
      applyRobotState("idle");
    }
  }
}

function pickRecorderMimeType() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = String(reader.result || "");
      const idx = result.indexOf(",");
      resolve(idx >= 0 ? result.slice(idx + 1) : result);
    };
    reader.onerror = () => reject(new Error("Failed to encode recorded audio."));
    reader.readAsDataURL(blob);
  });
}

function captureBrowserUtterance(runId) {
  return new Promise((resolve) => {
    if (!browserVoiceActive || runId !== browserVoiceRunId || !browserMicStream || !browserAudioCtx) {
      resolve({ blob: null, speechDetected: false });
      return;
    }

    const sourceNode = browserAudioCtx.createMediaStreamSource(browserMicStream);
    const analyser = browserAudioCtx.createAnalyser();
    analyser.fftSize = 1024;
    sourceNode.connect(analyser);
    const timeData = new Uint8Array(analyser.fftSize);

    const mimeType = pickRecorderMimeType();
    const recorder = mimeType
      ? new MediaRecorder(browserMicStream, { mimeType })
      : new MediaRecorder(browserMicStream);
    browserRecorder = recorder;

    const chunks = [];
    let settled = false;
    let speechDetected = false;
    let speechStreak = 0;
    let silenceStart = 0;
    let noiseFloor = 0.008;
    const startedAt = performance.now();

    const finish = (hasSpeech) => {
      if (settled) return;
      settled = true;
      clearInterval(vadTimer);
      try {
        sourceNode.disconnect();
      } catch {
        // Ignore disconnect errors.
      }
      if (recorder.state !== "inactive") {
        recorder.onstop = () => {
          const outMime = recorder.mimeType || mimeType || "audio/webm";
          const outBlob = hasSpeech && chunks.length ? new Blob(chunks, { type: outMime }) : null;
          if (browserRecorder === recorder) browserRecorder = null;
          resolve({ blob: outBlob, mimeType: outMime, speechDetected: hasSpeech });
        };
        try {
          recorder.stop();
        } catch {
          if (browserRecorder === recorder) browserRecorder = null;
          resolve({ blob: null, speechDetected: false });
        }
      } else {
        if (browserRecorder === recorder) browserRecorder = null;
        resolve({ blob: null, speechDetected: false });
      }
    };

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        chunks.push(ev.data);
      }
    };

    const vadTimer = setInterval(() => {
      if (!browserVoiceActive || runId !== browserVoiceRunId) {
        finish(false);
        return;
      }

      analyser.getByteTimeDomainData(timeData);
      let sumSquares = 0;
      for (let i = 0; i < timeData.length; i += 1) {
        const sample = (timeData[i] - 128) / 128;
        sumSquares += sample * sample;
      }
      const rms = Math.sqrt(sumSquares / timeData.length);
      const elapsed = performance.now() - startedAt;

      const speechThresh = Math.max(0.018, noiseFloor * 2.4);
      const silenceThresh = Math.max(0.013, noiseFloor * 1.7);

      if (!speechDetected) {
        if (rms >= speechThresh) {
          speechStreak += 1;
          if (speechStreak >= 2) {
            speechDetected = true;
            silenceStart = 0;
          }
        } else {
          speechStreak = 0;
          noiseFloor = 0.92 * noiseFloor + 0.08 * Math.min(rms, 0.04);
          if (elapsed >= 9000) {
            finish(false);
          }
        }
      } else {
        if (rms < silenceThresh) {
          if (!silenceStart) {
            silenceStart = performance.now();
          } else if (performance.now() - silenceStart >= 1300) {
            finish(true);
            return;
          }
        } else {
          silenceStart = 0;
        }
        if (elapsed >= 25000) {
          finish(true);
        }
      }
    }, 60);

    try {
      recorder.start(200);
    } catch {
      clearInterval(vadTimer);
      try {
        sourceNode.disconnect();
      } catch {
        // Ignore.
      }
      resolve({ blob: null, speechDetected: false });
    }
  });
}

function cleanupBrowserMic() {
  if (browserRecorder && browserRecorder.state !== "inactive") {
    try {
      browserRecorder.stop();
    } catch {
      // Ignore.
    }
  }
  browserRecorder = null;
  if (browserMicStream) {
    browserMicStream.getTracks().forEach((track) => track.stop());
    browserMicStream = null;
  }
  if (browserAudioCtx) {
    try {
      browserAudioCtx.close();
    } catch {
      // Ignore.
    }
    browserAudioCtx = null;
  }
}

async function stopBrowserVoiceSession() {
  browserVoiceRunId += 1;
  browserVoiceActive = false;
  cleanupBrowserMic();
  stopBrowserTTS();
  syncVoiceButtons(false, false);
  applyRobotState("idle");
}

async function startBrowserVoiceSession() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
    addMessage("System", "Your browser does not support microphone recording.", { type: "error" });
    syncVoiceButtons(false, false);
    return;
  }

  stopBrowserTTS();
  const runId = ++browserVoiceRunId;

  try {
    browserMicStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    browserAudioCtx = new AudioCtx();
    if (browserAudioCtx.state === "suspended") {
      await browserAudioCtx.resume();
    }
  } catch (error) {
    cleanupBrowserMic();
    syncVoiceButtons(false, false);
    addMessage("System", error.message || "Microphone access was denied.", { type: "error" });
    return;
  }

  browserVoiceActive = true;
  syncVoiceButtons(true, false);
  applyMoodAndAction("neutral", "none");

  try {
    while (browserVoiceActive && runId === browserVoiceRunId) {
      applyRobotState("listening");
      const captured = await captureBrowserUtterance(runId);
      if (!browserVoiceActive || runId !== browserVoiceRunId) break;
      if (!captured.speechDetected || !captured.blob) {
        continue;
      }

      applyRobotState("thinking");
      const audioBase64 = await blobToBase64(captured.blob);
      const sttRes = await fetch("/stt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_base64: audioBase64, mime_type: captured.mimeType || "audio/webm" }),
      });
      const sttData = await sttRes.json();
      if (!browserVoiceActive || runId !== browserVoiceRunId) break;

      if (!sttRes.ok) {
        throw new Error(sttData.detail || "Speech-to-text failed.");
      }
      const transcription = (sttData.transcription || "").trim();
      if (!transcription) {
        continue;
      }

      addMessage("You (Voice)", transcription, { type: "user", tag: "mic" });

      if (sttData.is_stop_command) {
        addMessage("System", "Stopping voice conversation. Press Start Conversation anytime.", {
          type: "info",
        });
        applyMoodAndAction("sleepy", "none");
        break;
      }

      const chatRes = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: transcription, speak: false, source: "voice" }),
      });
      const chatData = await chatRes.json();
      if (!browserVoiceActive || runId !== browserVoiceRunId) break;
      if (!chatRes.ok) {
        throw new Error(chatData.detail || "Failed to generate reply.");
      }

      addMessage("ChatMover", chatData.reply, {
        type: "bot",
        tag: chatData.mood || "neutral",
      });
      applyMoodAndAction(chatData.mood, chatData.action);

      await playBrowserTTS(chatData.reply, chatData.language || "");
      if (!browserVoiceActive || runId !== browserVoiceRunId) break;
      await new Promise((r) => setTimeout(r, 250));
    }
  } catch (error) {
    if (browserVoiceActive) {
      addMessage("System", error.message || "Voice conversation interrupted.", { type: "error" });
    }
  } finally {
    if (runId === browserVoiceRunId) {
      browserVoiceActive = false;
      cleanupBrowserMic();
      syncVoiceButtons(false, browserTtsActive);
      if (!browserTtsActive) {
        applyRobotState("idle");
      }
    }
  }
}

async function startConversation() {
  if (voiceSessionActive || isTextRequestActive) return;

  if (isCloudMode) {
    startVoiceBtn.disabled = true;
    await startBrowserVoiceSession();
    return;
  }

  startVoiceBtn.disabled = true;
  try {
    const response = await fetch("/voice/start", { method: "POST" });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Failed to start voice conversation.");
    }

    if (typeof data.latest_event_id === "number") {
      lastEventId = data.latest_event_id;
    }

    syncVoiceButtons(Boolean(data.active));
    applyMoodAndAction("neutral", "none");
    applyRobotState(data.state || "listening");
    startFastStatusPolling();
  } catch (error) {
    syncVoiceButtons(false);
    addMessage("System", error.message || "Could not start voice conversation.", {
      type: "error",
    });
  }
}

async function stopConversation() {
  if (isCloudMode) {
    if (browserVoiceActive) {
      await stopBrowserVoiceSession();
    } else {
      stopBrowserTTS();
    }
    return;
  }

  const endpoint = voiceSessionActive ? "/voice/stop" : "/tts/stop";
  stopVoiceBtn.disabled = true;
  stopFastStatusPolling();

  try {
    const response = await fetch(endpoint, { method: "POST" });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Failed to stop voice conversation.");
    }

    if (typeof data.latest_event_id === "number") {
      lastEventId = data.latest_event_id;
    }
    syncVoiceButtons(false, false);
    applyRobotState(data.state || "standby");
    await fetchRobotStatus();
  } catch (error) {
    addMessage("System", error.message || "Could not stop voice conversation.", {
      type: "error",
    });
    await fetchRobotStatus();
  }
}

async function toggleWakeWord() {
  if (voiceSessionActive || !wakeWordAvailable) return;
  wakeToggleBtn.disabled = true;

  try {
    const endpoint = wakeWordActive ? "/wake-word/stop" : "/wake-word/start";
    const response = await fetch(endpoint, { method: "POST" });
    if (!response.ok) {
      throw new Error("Failed to toggle wake-word monitoring.");
    }
    await fetchRobotStatus();
  } catch (error) {
    addMessage("System", error.message || "Could not update wake-word monitoring.", {
      type: "error",
    });
  } finally {
    wakeToggleBtn.disabled = voiceSessionActive || !wakeWordAvailable;
  }
}

async function clearMemory() {
  const confirmed = window.confirm(
    "Clear all saved conversation history and personal memories from SQLite?"
  );
  if (!confirmed) return;

  clearHistoryBtn.disabled = true;
  try {
    const response = await fetch("/history/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm: true, scope: "all" }),
    });
    if (!response.ok) {
      throw new Error("Failed to clear conversation memory.");
    }
    chatMessages.innerHTML = "";
    memoryDrawerResults.innerHTML = "";
    addMessage("System", "Conversation history and long-term memories cleared.", { type: "info" });
  } catch (error) {
    addMessage("System", error.message || "Could not clear conversation memory.", {
      type: "error",
    });
  } finally {
    clearHistoryBtn.disabled = false;
  }
}

function renderMemoryItems(items, mode = "memories") {
  memoryDrawerResults.innerHTML = "";
  if (!items || items.length === 0) {
    memoryDrawerResults.textContent =
      mode === "search" ? "No matching past messages found." : "No long-term personal memories saved yet.";
    return;
  }

  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "memory-item";

    const textWrap = document.createElement("div");
    const mainText = document.createElement("div");
    mainText.textContent = mode === "search" ? item.text : item.content;
    const meta = document.createElement("div");
    meta.className = "memory-item-meta";
    meta.textContent =
      mode === "search"
        ? `${item.role} · ${String(item.created_at || "").slice(0, 10)}`
        : `${item.category} · updated ${String(item.updated_at || "").slice(0, 10)}`;

    textWrap.appendChild(mainText);
    textWrap.appendChild(meta);
    row.appendChild(textWrap);

    if (mode === "memories") {
      const actions = document.createElement("div");
      actions.className = "memory-item-actions";

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "memory-mini-btn";
      editBtn.textContent = "Edit";
      editBtn.addEventListener("click", () => editStoredMemory(item.id, item.content));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "memory-mini-btn";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => deleteStoredMemory(item.id));

      actions.appendChild(editBtn);
      actions.appendChild(delBtn);
      row.appendChild(actions);
    }

    memoryDrawerResults.appendChild(row);
  });
}

async function loadLongTermMemories() {
  try {
    const response = await fetch("/memories?limit=20", { cache: "no-store" });
    if (!response.ok) return;
    const data = await response.json();
    renderMemoryItems(data.memories || [], "memories");
  } catch {
    memoryDrawerResults.textContent = "Could not load memories.";
  }
}

async function searchMemoryArchive(query) {
  const clean = query.trim();
  if (!clean) {
    await loadLongTermMemories();
    return;
  }
  try {
    const response = await fetch(`/history/search?q=${encodeURIComponent(clean)}&limit=15`, {
      cache: "no-store",
    });
    if (!response.ok) return;
    const data = await response.json();
    renderMemoryItems(data.matches || [], "search");
  } catch {
    memoryDrawerResults.textContent = "Search failed.";
  }
}

async function editStoredMemory(memoryId, currentContent) {
  const updated = window.prompt("Update this stored memory:", currentContent);
  if (!updated || !updated.trim()) return;
  const response = await fetch(`/memories/${memoryId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content: updated.trim() }),
  });
  if (response.ok) {
    await loadLongTermMemories();
  }
}

async function deleteStoredMemory(memoryId) {
  const response = await fetch(`/memories/${memoryId}`, { method: "DELETE" });
  if (response.ok) {
    await loadLongTermMemories();
  }
}

async function sendTextMessage(messageText) {
  const cleanMessage = messageText.trim();
  if (!cleanMessage || isTextRequestActive) return;

  addMessage("You", cleanMessage, { type: "user", tag: "text" });
  chatInput.value = "";
  setTextControlsBusy(true);
  if (!voiceSessionActive) {
    applyRobotState("thinking");
  }

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: cleanMessage,
        speak: isCloudMode ? false : autoSpeakEnabled,
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Text chat request failed.");
    }

    addMessage("ChatMover", data.reply, {
      type: "bot",
      tag: data.mood || "neutral",
    });
    applyMoodAndAction(data.mood, data.action);
    if (!isCloudMode && autoSpeakEnabled && !voiceSessionActive) {
      startFastStatusPolling();
    }
    if (isCloudMode && autoSpeakEnabled && !browserVoiceActive) {
      void playBrowserTTS(data.reply, data.language || "");
    }
  } catch (error) {
    addMessage("System", error.message || "Failed to send message.", {
      type: "error",
    });
  } finally {
    setTextControlsBusy(false);
    await fetchRobotStatus();
    chatInput.focus();
  }
}

startVoiceBtn.addEventListener("click", startConversation);
stopVoiceBtn.addEventListener("click", stopConversation);
wakeToggleBtn.addEventListener("click", toggleWakeWord);
clearHistoryBtn.addEventListener("click", clearMemory);

if (autoSpeakToggle) {
  autoSpeakToggle.addEventListener("change", async () => {
    autoSpeakEnabled = Boolean(autoSpeakToggle.checked);
    localStorage.setItem("mini_companion_auto_speak", String(autoSpeakEnabled));
    if (!autoSpeakEnabled && chatTtsActive) {
      if (isCloudMode) {
        stopBrowserTTS();
      } else {
        await fetch("/tts/stop", { method: "POST" });
        await fetchRobotStatus();
      }
    }
  });
}

toggleMemoryBtn.addEventListener("click", async () => {
  const isHidden = memoryDrawer.hasAttribute("hidden");
  if (isHidden) {
    memoryDrawer.removeAttribute("hidden");
    await loadLongTermMemories();
  } else {
    memoryDrawer.setAttribute("hidden", "");
  }
});

memorySearchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  searchMemoryArchive(memorySearchInput.value);
});

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendTextMessage(chatInput.value);
});

promptChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    const prompt = chip.getAttribute("data-prompt") || "";
    sendTextMessage(prompt);
  });
});

// Load persisted SQLite history and poll status (faster while wake-word or voice is active).
loadSavedHistory();
fetchRobotStatus();
setInterval(() => {
  if (!voiceSessionActive && !isTextRequestActive) {
    fetchRobotStatus();
  }
}, 900);
