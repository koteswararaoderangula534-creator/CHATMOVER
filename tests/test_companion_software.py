"""Comprehensive non-hardware software test suite for ChatMover.

Covers TEST 1 through TEST 9 (SQLite persistence across restarts, long-term
personal facts, FTS5 historical search, follow-up/project context retrieval,
memory updates/corrections, bounded retrieval without full-DB loads,
Telugu/English/Tenglish preservation, stop-commands/wake-word/TTS splitting,
and confirmed memory clearing), plus corruption recovery and secret filtering.
"""

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from backend.api import routes
from backend.config import personality
from backend.config.settings import settings
from backend.core import orchestrator
from backend.core.state import RobotState, get_state, set_state
from backend.services import llm_service, memory_service, stt_service, tts_service, wake_word_service


class LongTermMemoryAndIntegrationTests(unittest.TestCase):
    """Covers TESTS 1-9 without opening microphone/speaker or calling live Gemini."""

    def test_1_save_conversation_restart_backend_and_retrieve(self) -> None:
        """TEST 1: Save a conversation, simulate backend restart, and retrieve it."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test1.db"

            async def run_flow() -> None:
                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch(
                        "backend.core.orchestrator.generate_reply_with_memory",
                        return_value={
                            "reply": "A stack works on Last In First Out order.",
                            "mood": "happy",
                            "action": "nod",
                            "memory_updates": [],
                            "llm_ms": 12.0,
                        },
                    ),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    await orchestrator.initialize_memory()

                    resp = await routes.chat(routes.ChatRequest(message="Explain stacks simply", speak=False))
                    self.assertIn("Last In First Out", resp.reply)
                    await orchestrator.flush_pending_db_writes()

                    # Simulate full backend restart: wipe RAM state and re-initialize from SQLite.
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    await orchestrator.initialize_memory()

                    self.assertEqual(len(orchestrator._conversation_history), 1)
                    self.assertEqual(orchestrator._conversation_history[0][0], "Explain stacks simply")
                    history = await routes.history_list(limit=10)
                    self.assertEqual(len(history["messages"]), 2)

            asyncio.run(run_flow())

    def test_2_save_personal_fact_and_recall_in_new_session(self) -> None:
        """TEST 2: Save an important personal fact and recall it in a new session."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test2.db"

            async def run_flow() -> None:
                captured_contexts: list[dict] = []

                def fake_llm(user_question, history=None, memory_context=None):
                    captured_contexts.append(memory_context or {})
                    if "my name is" in user_question.lower():
                        return {
                            "reply": "Nice to meet you, Kotesh! I will remember your project.",
                            "mood": "happy",
                            "action": "nod",
                            "memory_updates": [
                                {
                                    "key": "user_identity:name",
                                    "category": "identity",
                                    "content": "User's name is Kotesh.",
                                },
                                {
                                    "key": "project:chatmover",
                                    "category": "project",
                                    "content": "User is building ChatMover with ESP32.",
                                },
                            ],
                            "llm_ms": 10.0,
                        }
                    return {
                        "reply": "Your name is Kotesh and you are building ChatMover.",
                        "mood": "happy",
                        "action": "none",
                        "memory_updates": [],
                        "llm_ms": 10.0,
                    }

                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch("backend.core.orchestrator.generate_reply_with_memory", side_effect=fake_llm),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    await routes.chat(
                        routes.ChatRequest(
                            message="My name is Kotesh and I am building ChatMover.",
                            speak=False,
                        )
                    )

                    # New session & restart: clear RAM, reload, and ask in a fresh session.
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._current_session_id = "session_new"
                    await routes.chat(routes.ChatRequest(message="What is my name and project?", speak=False))
                    await orchestrator.flush_pending_db_writes()

                    last_ctx = captured_contexts[-1]
                    fact_texts = " ".join(f["content"] for f in last_ctx["facts"])
                    self.assertIn("Kotesh", fact_texts)
                    self.assertIn("ChatMover", fact_texts)

            asyncio.run(run_flow())

    def test_3_retrieve_older_conversation_by_topic(self) -> None:
        """TEST 3: Retrieve an older conversation by topic via SQLite FTS5."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test3.db"
            memory_service.init_db(db_path=db_path)

            old_time = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
            memory_service.save_turn(
                "How should we wire the OLED SSD1306 display to ESP32?",
                "Connect SDA to GPIO 21 and SCL to GPIO 22 on the ESP32.",
                session_id="old_hw_session",
                created_at=old_time,
                db_path=db_path,
            )
            # Push 15 newer unrelated turns so the OLED turn is outside the recent window.
            for idx in range(15):
                memory_service.save_turn(
                    f"Casual math question {idx}",
                    f"Math answer {idx}",
                    session_id="newer_session",
                    db_path=db_path,
                )

            matches = memory_service.search_conversations("OLED SSD1306 GPIO", limit=5, db_path=db_path)
            self.assertTrue(any("GPIO 21" in m["text"] or "SSD1306" in m["text"] for m in matches))

            ctx = memory_service.retrieve_memory_context(
                "Remind me what pins we chose for OLED SSD1306",
                exclude_recent_messages=10,
                db_path=db_path,
            )
            arch_texts = " ".join(m["content"] for m in ctx["archive_matches"])
            self.assertIn("GPIO 21", arch_texts)

    def test_4_followup_question_connects_earlier_project_and_yesterday(self) -> None:
        """TEST 4: Connect follow-up references like 'that project' and 'yesterday'."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test4.db"
            memory_service.init_db(db_path=db_path)

            yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
            memory_service.save_turn(
                "We decided to use TB6612FNG motor driver for our robot.",
                "Great choice, TB6612FNG is much more efficient than L298N.",
                session_id="yesterday_session",
                created_at=yesterday,
                db_path=db_path,
            )
            # Add enough newer messages to force retrieval from archive + session summary.
            for i in range(6):
                memory_service.save_turn(f"Topic {i}", f"Reply {i}", session_id="today", db_path=db_path)

            ctx = memory_service.retrieve_memory_context(
                "Let's continue where we stopped yesterday on that project",
                exclude_recent_messages=10,
                db_path=db_path,
            )
            prompt_text = llm_service._build_system_instruction(ctx)
            self.assertIn("TB6612FNG", prompt_text)
            self.assertIn("Earlier Session Summaries", prompt_text)

    def test_5_update_old_memory_replaces_outdated_fact(self) -> None:
        """TEST 5: Updating an old memory replaces outdated information cleanly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test5.db"
            memory_service.init_db(db_path=db_path)

            memory_service.upsert_memory(
                "preference:tts_voice",
                "User prefers English voice only.",
                category="preference",
                db_path=db_path,
            )
            memory_service.upsert_memory(
                "preference:tts_voice",
                "User prefers natural Telugu-English mixed voice.",
                category="preference",
                db_path=db_path,
            )

            memories = memory_service.get_all_memories(limit=10, db_path=db_path)
            self.assertEqual(len(memories), 1)
            self.assertIn("Telugu-English", memories[0]["content"])

            # Also verify API update by ID.
            mem_id = memories[0]["id"]
            self.assertTrue(
                memory_service.update_memory_by_id(
                    mem_id,
                    "User prefers female Telugu and English voices.",
                    db_path=db_path,
                )
            )
            updated = memory_service.get_all_memories(limit=10, db_path=db_path)[0]
            self.assertEqual(updated["content"], "User prefers female Telugu and English voices.")

    def test_6_retrieval_does_not_load_entire_database(self) -> None:
        """TEST 6: Verify memory retrieval returns bounded slices, not the full archive."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test6.db"
            memory_service.init_db(db_path=db_path)

            for i in range(120):
                memory_service.save_turn(
                    f"Archive message number {i} about topic_{i}",
                    f"Archive reply number {i} with explanation_{i}",
                    session_id=f"sess_{i % 10}",
                    db_path=db_path,
                )
            for j in range(25):
                memory_service.upsert_memory(f"fact:{j}", f"Stored personal note {j}", db_path=db_path)

            ctx = memory_service.retrieve_memory_context(
                "Tell me about topic_12 and personal note 5",
                exclude_recent_messages=10,
                max_facts=6,
                max_archive_matches=4,
                max_summaries=2,
                db_path=db_path,
            )
            self.assertLessEqual(len(ctx["facts"]), 6)
            self.assertLessEqual(len(ctx["archive_matches"]), 4)
            self.assertLessEqual(len(ctx["session_summaries"]), 2)

    def test_7_telugu_english_tenglish_preservation_and_tts_routing(self) -> None:
        """TEST 7: Preserve Telugu, English, Tenglish text, FTS search, and TTS segments."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test7.db"
            memory_service.init_db(db_path=db_path)

            tenglish_q = "Python లో neural networks ఎలా పనిచేస్తాయి?"
            tenglish_a = "Neural networks అనేవి examples నుండి patterns నేర్చుకుంటాయి. Simple గా చెప్పాలంటే brain లో neurons లాగా పనిచేస్తాయి."
            memory_service.save_turn(tenglish_q, tenglish_a, source="voice", db_path=db_path)

            matches = memory_service.search_conversations("neural networks నేర్చుకుంటాయి", db_path=db_path)
            self.assertGreaterEqual(len(matches), 1)
            self.assertIn("neural networks", matches[0]["text"])

            # Voice auto-routing & long-answer splitting.
            self.assertEqual(tts_service._select_voice("Hello Python friend"), settings.tts_voice_en)
            self.assertEqual(tts_service._select_voice(tenglish_a), settings.tts_voice_te)

            long_reply = " ".join(["This is a helpful step by step explanation."] * 10)
            segments = tts_service._split_speech_segments(long_reply, max_chars=120)
            self.assertGreater(len(segments), 1)
            self.assertTrue(all(len(seg) <= 120 for seg in segments))

    def test_8_stop_commands_wake_word_and_voice_flow_compatible(self) -> None:
        """TEST 8: Verify standalone 'No' stop command, ChatMover Vosk wake word, and standby resume."""
        for phrase in ["No", "No.", "NO!", "no", "  no,  "]:
            self.assertTrue(orchestrator.is_voice_stop_command(phrase))

        for non_stop in [
            "No problem",
            "There is no Wi-Fi",
            "No, explain loops",
            "I don't know",
            "No?",
            "What is a stop bit in UART?",
        ]:
            self.assertFalse(orchestrator.is_voice_stop_command(non_stop))

        self.assertTrue(wake_word_service.is_wake_word_available())
        grammar_phrase = wake_word_service._build_vosk_grammar_phrase("ChatMover")
        self.assertEqual(grammar_phrase, "chat mover")

        model = wake_word_service._get_vosk_model()
        recognizer = wake_word_service.KaldiRecognizer(model, 16000, json.dumps([grammar_phrase, "[unk]"]))
        recognizer.AcceptWaveform(b"\x00\x00" * 3200)
        self.assertTrue(wake_word_service.matches_wake_phrase("chat mover", "ChatMover"))
        self.assertTrue(wake_word_service.matches_wake_phrase("ChatMover", "chat mover"))

        async def run_stop_flow() -> None:
            stop_event = threading.Event()
            orchestrator._voice_session_id += 1
            sid = orchestrator._voice_session_id
            orchestrator._voice_session_active = True
            wake_resumed = False

            async def fake_listen(stop_event=None):
                return {"success": True, "cancelled": False, "transcription": "No.", "message": "ok"}

            async def fake_wake():
                nonlocal wake_resumed
                wake_resumed = True
                orchestrator._wake_word_active = True
                set_state(RobotState.STANDBY)
                return {"active": True, "state": "standby", "message": "ok"}

            with (
                patch("backend.core.orchestrator.listen_for_utterance", side_effect=fake_listen),
                patch("backend.core.orchestrator.handle_text_message") as mock_llm,
                patch("backend.core.orchestrator.start_wake_word_listener", side_effect=fake_wake),
                patch("backend.core.orchestrator.stop_speaking"),
            ):
                await orchestrator._voice_session_loop(sid, stop_event)
                mock_llm.assert_not_called()

            self.assertTrue(wake_resumed)
            self.assertEqual(get_state(), RobotState.STANDBY)
            self.assertFalse(orchestrator._tts_playback_lock.locked())
            self.assertFalse(orchestrator._session_lock.locked())

        asyncio.run(run_stop_flow())

    def test_9_clear_memory_requires_explicit_confirmation(self) -> None:
        """TEST 9: Clearing memory requires confirm=True and clears only selected scope."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test9.db"

            async def run_flow() -> None:
                with patch.object(memory_service, "get_database_path", return_value=db_path):
                    memory_service.init_db(db_path=db_path)
                    memory_service.save_turn("Hello", "Hi!", db_path=db_path)
                    memory_service.upsert_memory("user_identity:name", "User's name is Kotesh.", db_path=db_path)

                    # Unconfirmed clear must fail safely and keep all data intact.
                    with self.assertRaises(HTTPException) as ctx:
                        await routes.history_clear(routes.ClearHistoryRequest(confirm=False, scope="all"))
                    self.assertEqual(ctx.exception.status_code, 400)
                    self.assertEqual(len(memory_service.get_recent_messages(db_path=db_path)), 2)
                    self.assertEqual(len(memory_service.get_all_memories(db_path=db_path)), 1)

                    # Clear only archive first; facts remain.
                    res_arch = await routes.history_clear(routes.ClearHistoryRequest(confirm=True, scope="archive"))
                    self.assertTrue(res_arch["cleared"])
                    self.assertEqual(len(memory_service.get_recent_messages(db_path=db_path)), 0)
                    self.assertEqual(len(memory_service.get_all_memories(db_path=db_path)), 1)

                    # Clear remaining facts with confirmation.
                    res_facts = await routes.history_clear(routes.ClearHistoryRequest(confirm=True, scope="facts"))
                    self.assertTrue(res_facts["cleared"])
                    self.assertEqual(len(memory_service.get_all_memories(db_path=db_path)), 0)

            asyncio.run(run_flow())

    def test_secret_filtering_and_corrupted_db_recovery(self) -> None:
        """Verify secrets are never stored and corrupted DB files recover safely."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "corrupt.db"
            db_path.write_text("NOT A VALID SQLITE DATABASE HEADER", encoding="utf-8")

            self.assertTrue(memory_service.init_db(db_path=db_path))
            backups = list(Path(tmp_dir).glob("corrupt.corrupt.*.bak"))
            self.assertEqual(len(backups), 1)

            self.assertFalse(
                memory_service.save_turn(
                    "My api_key=AIzaSyDummySecretKey1234567890",
                    "Okay",
                    db_path=db_path,
                )
            )
            self.assertFalse(
                memory_service.upsert_memory(
                    "secret",
                    "password is supersecret123",
                    db_path=db_path,
                )
            )

    def test_10_auto_speak_enabled_and_disabled_without_blocking_chat(self) -> None:
        """TEST 10: Auto-Speak speaks /chat replies in background and respects speak=False."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test10.db"

            async def run_flow() -> None:
                spoken_calls: list[str] = []
                tts_started = asyncio.Event()
                tts_release = asyncio.Event()

                async def fake_speak(text, voice=None, stop_event=None):
                    spoken_calls.append(text)
                    tts_started.set()
                    await tts_release.wait()
                    return {"success": True, "cancelled": False, "voice": "te-IN-ShrutiNeural"}

                tenglish_reply = "Loops అంటే ఒక task ను repeat చేయడం."

                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch("backend.core.orchestrator.is_wake_word_available", return_value=False),
                    patch("backend.core.orchestrator.speak_text", side_effect=fake_speak),
                    patch(
                        "backend.core.orchestrator.generate_reply_with_memory",
                        return_value={
                            "reply": tenglish_reply,
                            "mood": "happy",
                            "action": "nod",
                            "memory_updates": [],
                            "llm_ms": 11.0,
                        },
                    ),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._voice_session_active = False

                    # Default speak=True returns immediately even while fake_speak is waiting.
                    resp = await asyncio.wait_for(
                        routes.chat(routes.ChatRequest(message="Explain loops in Tenglish")),
                        timeout=0.5,
                    )
                    self.assertEqual(resp.reply, tenglish_reply)
                    await asyncio.wait_for(tts_started.wait(), timeout=1.0)
                    self.assertTrue(orchestrator.is_chat_tts_active())
                    tts_release.set()
                    await orchestrator.stop_chat_tts(return_to_standby=False)

                    # speak=False skips TTS completely.
                    spoken_calls_before = len(spoken_calls)
                    resp2 = await routes.chat(
                        routes.ChatRequest(message="Silent mode check", speak=False)
                    )
                    self.assertEqual(resp2.reply, tenglish_reply)
                    await asyncio.sleep(0.05)
                    self.assertEqual(len(spoken_calls), spoken_calls_before)
                    self.assertEqual(spoken_calls, [tenglish_reply])
                    await orchestrator.flush_pending_db_writes()

            asyncio.run(run_flow())

    def test_11_stop_interrupts_chat_tts_and_restores_wake_word(self) -> None:
        """TEST 11: Stop immediately cancels chat TTS and restores wake-word STANDBY."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test11.db"

            async def run_flow() -> None:
                started = asyncio.Event()
                stopped_observed = asyncio.Event()
                wake_restarted = 0

                async def fake_speak(text, voice=None, stop_event=None):
                    started.set()
                    while stop_event and not stop_event.is_set():
                        await asyncio.sleep(0.01)
                    stopped_observed.set()
                    return {"success": False, "cancelled": True, "voice": "en-IN-NeerjaNeural"}

                async def fake_wake_start():
                    nonlocal wake_restarted
                    wake_restarted += 1
                    orchestrator._wake_word_active = True
                    set_state(RobotState.STANDBY)
                    return {"active": True, "state": "standby", "message": "ok"}

                async def fake_stop_wake():
                    orchestrator._wake_word_active = False
                    return None

                orchestrator._memory_loaded = False
                orchestrator._conversation_history.clear()
                orchestrator._voice_session_active = False
                orchestrator._wake_word_active = True
                set_state(RobotState.STANDBY)

                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch("backend.core.orchestrator.is_wake_word_available", return_value=True),
                    patch("backend.core.orchestrator._stop_wake_word_locked", side_effect=fake_stop_wake),
                    patch("backend.core.orchestrator.start_wake_word_listener", side_effect=fake_wake_start),
                    patch("backend.core.orchestrator.speak_text", side_effect=fake_speak),
                    patch("backend.core.orchestrator.stop_speaking") as mock_stop_audio,
                    patch(
                        "backend.core.orchestrator.generate_reply_with_memory",
                        return_value={
                            "reply": "Here is a detailed explanation of recursion.",
                            "mood": "happy",
                            "action": "none",
                            "memory_updates": [],
                            "llm_ms": 9.0,
                        },
                    ),
                ):
                    await routes.chat(routes.ChatRequest(message="Explain recursion"))
                    await asyncio.wait_for(started.wait(), timeout=1.0)
                    # Wake-word must be paused during playback to prevent speaker-to-mic echo.
                    self.assertFalse(orchestrator.is_wake_word_active())
                    self.assertEqual(get_state(), RobotState.SPEAKING)

                    stop_res = await routes.tts_stop()
                    self.assertTrue(stopped_observed.is_set())
                    mock_stop_audio.assert_called()
                    self.assertEqual(stop_res["state"], "standby")
                    self.assertGreaterEqual(wake_restarted, 1)
                    self.assertTrue(orchestrator.is_wake_word_active())
                    await orchestrator.flush_pending_db_writes()

            asyncio.run(run_flow())

    def test_12_rapid_consecutive_chat_messages_serialize_tts_safely(self) -> None:
        """TEST 12: Rapid chat messages cancel stale TTS and never overlap speak_text."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test12.db"

            async def run_flow() -> None:
                active_speakers = 0
                max_concurrent = 0
                completed_texts: list[str] = []

                async def fake_speak(text, voice=None, stop_event=None):
                    nonlocal active_speakers, max_concurrent
                    active_speakers += 1
                    max_concurrent = max(max_concurrent, active_speakers)
                    try:
                        for _ in range(15):
                            if stop_event and stop_event.is_set():
                                return {"success": False, "cancelled": True, "voice": "en-IN-NeerjaNeural"}
                            await asyncio.sleep(0.01)
                        completed_texts.append(text)
                        return {"success": True, "cancelled": False, "voice": "en-IN-NeerjaNeural"}
                    finally:
                        active_speakers -= 1

                def fake_llm(question, history=None, memory_context=None):
                    return {
                        "reply": f"Reply to {question}",
                        "mood": "happy",
                        "action": "none",
                        "memory_updates": [],
                        "llm_ms": 5.0,
                    }

                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch("backend.core.orchestrator.is_wake_word_available", return_value=False),
                    patch("backend.core.orchestrator.speak_text", side_effect=fake_speak),
                    patch("backend.core.orchestrator.stop_speaking"),
                    patch("backend.core.orchestrator.generate_reply_with_memory", side_effect=fake_llm),
                    patch.object(orchestrator, "_POST_SPEECH_COOLDOWN_SECONDS", 0.01),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._voice_session_active = False

                    await routes.chat(routes.ChatRequest(message="First"))
                    await asyncio.sleep(0.02)
                    await routes.chat(routes.ChatRequest(message="Second"))
                    await asyncio.sleep(0.02)
                    await routes.chat(routes.ChatRequest(message="Third"))

                    if orchestrator._chat_tts_task is not None:
                        await asyncio.wait_for(orchestrator._chat_tts_task, timeout=2.0)

                    self.assertEqual(max_concurrent, 1)
                    self.assertIn("Reply to Third", completed_texts)
                    self.assertNotIn("Reply to First", completed_texts)
                    await orchestrator.flush_pending_db_writes()

            asyncio.run(run_flow())

    def test_13_voice_session_cancels_chat_tts_and_shutdown_flushes_db(self) -> None:
        """TEST 13: Starting voice session cancels chat TTS and shutdown flushes pending DB writes."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test13.db"

            async def run_flow() -> None:
                chat_tts_cancelled = asyncio.Event()
                voice_listen_entered = asyncio.Event()

                async def slow_chat_speak(text, voice=None, stop_event=None):
                    while stop_event and not stop_event.is_set():
                        await asyncio.sleep(0.01)
                    chat_tts_cancelled.set()
                    return {"success": False, "cancelled": True, "voice": "en-IN-NeerjaNeural"}

                async def fake_listen(stop_event=None):
                    voice_listen_entered.set()
                    while stop_event and not stop_event.is_set():
                        await asyncio.sleep(0.01)
                    return {"success": False, "cancelled": True, "transcription": "", "message": "stopped"}

                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch("backend.core.orchestrator.is_wake_word_available", return_value=False),
                    patch("backend.core.orchestrator.speak_text", side_effect=slow_chat_speak),
                    patch("backend.core.orchestrator.stop_speaking"),
                    patch("backend.core.orchestrator.listen_for_utterance", side_effect=fake_listen),
                    patch(
                        "backend.core.orchestrator.generate_reply_with_memory",
                        return_value={
                            "reply": "Remembering your favorite IDE is VS Code.",
                            "mood": "happy",
                            "action": "nod",
                            "memory_updates": [
                                {
                                    "key": "preference:ide",
                                    "category": "preference",
                                    "content": "User prefers VS Code.",
                                }
                            ],
                            "llm_ms": 8.0,
                        },
                    ),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._voice_session_active = False

                    await routes.chat(routes.ChatRequest(message="I prefer VS Code"))
                    await asyncio.sleep(0.03)

                    await routes.voice_start()
                    await asyncio.wait_for(chat_tts_cancelled.wait(), timeout=1.0)
                    await asyncio.wait_for(voice_listen_entered.wait(), timeout=1.0)

                    await orchestrator.shutdown_audio_sessions()
                    self.assertEqual(len(memory_service.get_recent_messages(db_path=db_path)), 2)
                    memories = memory_service.get_all_memories(db_path=db_path)
                    self.assertTrue(any("VS Code" in m["content"] for m in memories))

            asyncio.run(run_flow())

    def test_14_thinking_config_compatibility_and_fallback(self) -> None:
        """TEST 14: ThinkingConfig matches model series and retries cleanly if rejected."""
        cfg_25 = llm_service._build_thinking_config("gemini-2.5-flash")
        self.assertIsNotNone(cfg_25)
        self.assertEqual(cfg_25.thinking_budget, 0)

        cfg_35 = llm_service._build_thinking_config("gemini-3.5-flash-lite")
        self.assertIsNotNone(cfg_35)
        self.assertIsNotNone(cfg_35.thinking_level)

        call_configs: list[object] = []

        class FakeModels:
            def generate_content(self, model, contents, config):
                call_configs.append(config)
                if getattr(config, "thinking_config", None) is not None:
                    raise ValueError("thinking_config is not supported for this model")

                class Resp:
                    parsed = llm_service._GeminiReplySchema(
                        reply="Hello cleanly!",
                        mood="happy",
                        action="none",
                        memory_updates=[],
                    )
                    text = ""

                return Resp()

        class FakeClient:
            models = FakeModels()

        fake_settings = SimpleNamespace(
            gemini_api_key="dummy-test-key",
            gemini_model="gemini-3.5-flash-lite",
        )
        with (
            patch.object(llm_service, "settings", fake_settings),
            patch("backend.services.llm_service._get_client", return_value=FakeClient()),
        ):
            res = llm_service.generate_reply_with_memory("Say hi")
            self.assertEqual(res["reply"], "Hello cleanly!")
            self.assertEqual(len(call_configs), 2)
            self.assertIsNotNone(getattr(call_configs[0], "thinking_config", None))
            self.assertIsNone(getattr(call_configs[1], "thinking_config", None))

    def test_15_chatmover_branding_and_identity(self) -> None:
        """TEST 15: Verify ChatMover identity across personality prompt and frontend UI."""
        self.assertEqual(personality.ROBOT_NAME, "ChatMover")
        self.assertIn("ChatMover — Your Personal AI Companion", personality.SYSTEM_PROMPT)

        index_html = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
        self.assertIn("<title>ChatMover — Your Personal AI Companion</title>", index_html)
        self.assertIn("<h1>ChatMover</h1>", index_html)
        self.assertIn('Say "ChatMover"', index_html)

    def test_16_typed_no_and_chat_auto_speak_during_active_voice_session(self) -> None:
        """TEST 16: Typed 'no' does not stop voice; chat TTS pauses mic, speaks, resumes or stops cleanly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test16.db"

            async def run_flow() -> None:
                listen_starts = 0
                listen_closed = asyncio.Event()
                tts_entered = asyncio.Event()
                tts_allow_finish = asyncio.Event()
                spoken_replies: list[str] = []
                wake_resumed = 0

                async def fake_listen(stop_event=None):
                    nonlocal listen_starts
                    listen_starts += 1
                    listen_closed.clear()
                    while stop_event and not stop_event.is_set():
                        await asyncio.sleep(0.01)
                    listen_closed.set()
                    return {"success": False, "cancelled": True, "transcription": "", "message": "paused"}

                async def fake_speak(text, voice=None, stop_event=None):
                    # Mic must already be closed before speaker playback begins.
                    self.assertTrue(listen_closed.is_set())
                    self.assertFalse(orchestrator.is_voice_session_active())
                    spoken_replies.append(text)
                    tts_entered.set()
                    while not tts_allow_finish.is_set():
                        if stop_event and stop_event.is_set():
                            return {"success": False, "cancelled": True, "voice": "en-IN-NeerjaNeural"}
                        await asyncio.sleep(0.01)
                    return {"success": True, "cancelled": False, "voice": "en-IN-NeerjaNeural"}

                async def fake_wake():
                    nonlocal wake_resumed
                    wake_resumed += 1
                    orchestrator._wake_word_active = True
                    set_state(RobotState.STANDBY)
                    return {"active": True, "state": "standby", "message": "ok"}

                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch("backend.core.orchestrator.is_wake_word_available", return_value=True),
                    patch("backend.core.orchestrator.listen_for_utterance", side_effect=fake_listen),
                    patch("backend.core.orchestrator.speak_text", side_effect=fake_speak),
                    patch("backend.core.orchestrator.stop_speaking"),
                    patch("backend.core.orchestrator.start_wake_word_listener", side_effect=fake_wake),
                    patch.object(orchestrator, "_POST_SPEECH_COOLDOWN_SECONDS", 0.01),
                    patch(
                        "backend.core.orchestrator.generate_reply_with_memory",
                        return_value={
                            "reply": "Got it, continuing our conversation cleanly.",
                            "mood": "happy",
                            "action": "none",
                            "memory_updates": [],
                            "llm_ms": 6.0,
                        },
                    ),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._voice_session_active = False
                    orchestrator._wake_word_active = False

                    # Start active voice session, then type 'no' in text chat.
                    await routes.voice_start()
                    await asyncio.sleep(0.03)
                    self.assertEqual(listen_starts, 1)

                    resp = await routes.chat(routes.ChatRequest(message="no"))
                    self.assertIn("continuing our conversation", resp.reply)

                    # Chat TTS pauses mic, speaks aloud, then automatically resumes listening.
                    await asyncio.wait_for(tts_entered.wait(), timeout=1.0)
                    tts_allow_finish.set()
                    if orchestrator._chat_tts_task is not None:
                        await asyncio.wait_for(orchestrator._chat_tts_task, timeout=1.0)
                    await asyncio.sleep(0.03)

                    self.assertEqual(spoken_replies, ["Got it, continuing our conversation cleanly."])
                    self.assertTrue(orchestrator.is_voice_session_active())
                    self.assertEqual(listen_starts, 2)

                    # If Stop Speaking is clicked while chat TTS paused voice, do NOT restart old voice session.
                    tts_entered.clear()
                    tts_allow_finish.clear()
                    await routes.chat(routes.ChatRequest(message="Explain stacks"))
                    await asyncio.wait_for(tts_entered.wait(), timeout=1.0)

                    stop_res = await routes.tts_stop()
                    await asyncio.sleep(0.03)
                    self.assertEqual(stop_res["state"], "standby")
                    self.assertFalse(orchestrator.is_voice_session_active())
                    self.assertEqual(listen_starts, 2)
                    self.assertGreaterEqual(wake_resumed, 1)

                    await orchestrator.shutdown_audio_sessions()
                    self.assertFalse(orchestrator._tts_playback_lock.locked())
                    self.assertFalse(orchestrator._session_lock.locked())
                    self.assertFalse(orchestrator._chat_tts_control_lock.locked())
                    self.assertFalse(orchestrator._history_lock.locked())

            asyncio.run(run_flow())

    def test_17_developer_profile_permanent_system_context(self) -> None:
        """TEST 17: Developer profile is always in Gemini system prompt across restarts & TTS."""
        profile = personality.DEVELOPER_PROFILE
        self.assertEqual(profile["full_name"], "Koteswararao Derangula")
        self.assertEqual(profile["preferred_name"], "Kotesh")
        self.assertEqual(profile["college"], "Andhra Loyola Institute of Engineering and Technology (ALIET)")
        self.assertEqual(profile["college_status"], "Autonomous")
        self.assertEqual(profile["course"], "B.Tech")
        self.assertEqual(
            profile["branch"],
            "Computer Science and Engineering (Artificial Intelligence and Machine Learning)",
        )
        self.assertEqual(profile["batch"], "2024–2028")
        for skill in ("Python", "Java", "C", "HTML", "CSS", "SQL", "MySQL", "MongoDB", "NumPy", "Pandas", "TensorFlow", "Scikit-learn", "Git", "GitHub", "Linux"):
            self.assertIn(skill, profile["technical_skills"])

        for sys_text in (
            personality.SYSTEM_PROMPT,
            llm_service._build_system_instruction(None),
            llm_service._build_system_instruction({"facts": [], "archive_matches": [], "session_summaries": []}),
        ):
            self.assertIn("DEVELOPER PROFILE", sys_text)
            self.assertIn("Koteswararao Derangula", sys_text)
            self.assertIn("Kotesh", sys_text)
            self.assertIn("Andhra Loyola Institute of Engineering and Technology (ALIET)", sys_text)
            self.assertIn("Never confuse the current speaker with your developer", sys_text)

        # Verify system_instruction reaches Gemini even after a simulated restart with an empty DB
        # and speaks developer responses automatically via TTS.
        captured_instructions: list[str] = []
        spoken_texts: list[str] = []

        class FakeModels:
            def generate_content(self, model, contents, config):
                captured_instructions.append(str(getattr(config, "system_instruction", "")))
                last_user = contents[-1].parts[0].text.lower()
                if "who developed" in last_user:
                    reply = "I was developed by Kotesh, whose full name is Koteswararao Derangula."
                elif "who is your developer" in last_user:
                    reply = "My developer is Koteswararao Derangula, also known as Kotesh."
                elif "who am i" in last_user:
                    reply = "You haven't told me your name yet, so I don't know who you are."
                else:
                    reply = (
                        "My developer Kotesh studies B.Tech in Computer Science and Engineering "
                        "with Artificial Intelligence and Machine Learning at Andhra Loyola Institute "
                        "of Engineering and Technology, batch 2024 to 2028."
                    )

                class Resp:
                    parsed = llm_service._GeminiReplySchema(
                        reply=reply,
                        mood="happy",
                        action="nod",
                        memory_updates=[],
                    )
                    text = ""

                return Resp()

        class FakeClient:
            models = FakeModels()

        async def fake_speak(text, voice=None, stop_event=None):
            spoken_texts.append(text)
            return {"success": True, "cancelled": False, "voice": "en-IN-NeerjaNeural"}

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test17.db"
            fake_settings = SimpleNamespace(
                gemini_api_key="dummy-test-key",
                gemini_model="gemini-2.5-flash",
            )

            async def run_flow() -> None:
                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch.object(llm_service, "settings", fake_settings),
                    patch("backend.services.llm_service._get_client", return_value=FakeClient()),
                    patch("backend.core.orchestrator.is_wake_word_available", return_value=False),
                    patch("backend.core.orchestrator.speak_text", side_effect=fake_speak),
                    patch.object(orchestrator, "_POST_SPEECH_COOLDOWN_SECONDS", 0.01),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._voice_session_active = False
                    await orchestrator.initialize_memory()

                    r1 = await routes.chat(routes.ChatRequest(message="Who developed you?"))
                    self.assertIn("Kotesh", r1.reply)
                    self.assertIn("Koteswararao Derangula", r1.reply)
                    if orchestrator._chat_tts_task is not None:
                        await asyncio.wait_for(orchestrator._chat_tts_task, timeout=1.0)

                    r2 = await routes.chat(routes.ChatRequest(message="Who am I?", speak=False))
                    self.assertNotIn("Kotesh", r2.reply)

                    await orchestrator.shutdown_audio_sessions()

            asyncio.run(run_flow())

        self.assertEqual(len(captured_instructions), 2)
        for inst in captured_instructions:
            self.assertIn("Koteswararao Derangula", inst)
            self.assertIn("Andhra Loyola Institute of Engineering and Technology (ALIET)", inst)
            self.assertIn("TensorFlow", inst)
        self.assertEqual(len(spoken_texts), 1)
        self.assertIn("Koteswararao Derangula", spoken_texts[0])

    def test_18_multilingual_voice_routing_switching_and_fts(self) -> None:
        """TEST 18: Verify female voice selection, mixed scripts, and multilingual FTS5 search."""
        cases = [
            ("नमस्ते, आप कैसे हैं?", None, "hi-IN-SwaraNeural", "hi"),
            ("வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?", None, "ta-IN-PallaviNeural", "ta"),
            ("ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?", None, "kn-IN-SapnaNeural", "kn"),
            ("നമസ്കാരം, സുഖമാണോ?", None, "ml-IN-SobhanaNeural", "ml"),
            ("नमस्कार, तुम्ही कसे आहात?", "mr", "mr-IN-AarohiNeural", "mr"),
            ("तुम्ही कसे आहात मित्र?", None, "mr-IN-AarohiNeural", "mr"),
            ("নমস্কার, আপনি কেমন আছেন?", None, "bn-IN-TanishaaNeural", "bn"),
            ("નમસ્તે, તમે કેમ છો?", None, "gu-IN-DhwaniNeural", "gu"),
            ("السلام علیکم، آپ کیسے ہیں؟", "ur", "ur-IN-GulNeural", "ur"),
            ("నమస్తే ఫ్రెండ్, ఎలా ఉన్నావు?", None, "te-IN-ShrutiNeural", "te"),
            ("Hello friend, let's learn Python!", None, "en-IN-NeerjaNeural", "en"),
            ("Hola amigo, ¿cómo estás?", "es", "es-ES-ElviraNeural", "es"),
            ("Bonjour mon ami!", "fr", "fr-FR-YvetteNeural", "fr"),
            ("こんにちは友達!", None, "ja-JP-NanamiNeural", "ja"),
        ]
        for text, hint, expected_voice, expected_lang in cases:
            self.assertEqual(tts_service.detect_text_language(text, hint_language=hint), expected_lang)
            self.assertEqual(tts_service._select_voice(text, language=hint), expected_voice)

        # Tamil text must NEVER be spoken using Telugu or English voices.
        tamil_voice = tts_service._select_voice("பைத்தான் என்பது ஒரு programming language.", language="en")
        self.assertEqual(tamil_voice, "ta-IN-PallaviNeural")

        # Mixed-language Hinglish and Tenglish route to Hindi/Telugu female voices cleanly.
        self.assertEqual(
            tts_service._select_voice("Python में loops बहुत आसान हैं।", language="hi"),
            "hi-IN-SwaraNeural",
        )
        self.assertEqual(
            tts_service._select_voice("Python లో functions చాలా easy.", language="te"),
            "te-IN-ShrutiNeural",
        )

        # Multilingual FTS5 search must retrieve Hindi, Tamil, Kannada, Malayalam, Bengali turns.
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "multi_fts.db"
            memory_service.init_db(db_path=db_path)
            turns = [
                ("पायथन में लूप्स कैसे काम करते हैं?", "लूप्स किसी काम को दोहराने के लिए होते हैं।"),
                ("பைத்தானில் loops எப்படி வேலை செய்கின்றன?", "Loops ஒரு செயலை மீண்டும் மீண்டும் செய்ய உதவுகின்றன."),
                ("ಪೈಥಾನ್ ನಲ್ಲಿ ಲೂಪ್ ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ?", "ಲೂಪ್ ಪುನರಾವರ್ತಿತ ಕೆಲಸಕ್ಕೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ."),
                ("പൈത്തണിൽ ലൂപ്പ് എങ്ങനെ പ്രവർത്തിക്കുന്നു?", "ലൂപ്പ് ആവർത്തനത്തിന് ഉപയോഗിക്കുന്നു."),
                ("পাইথনে লুপ কীভাবে কাজ করে?", "লুপ একই কাজ বারবার করতে সাহায্য করে।"),
            ]
            for q, a in turns:
                memory_service.save_turn(q, a, source="voice", db_path=db_path)

            self.assertTrue(memory_service.search_conversations("लूप्स", db_path=db_path))
            self.assertTrue(memory_service.search_conversations("பைத்தானில்", db_path=db_path))
            self.assertTrue(memory_service.search_conversations("ಪೈಥಾನ್", db_path=db_path))
            self.assertTrue(memory_service.search_conversations("പൈത്തണിൽ", db_path=db_path))
            self.assertTrue(memory_service.search_conversations("পাইথনে", db_path=db_path))

    def test_19_multilingual_chat_pipeline_and_tts_fallback(self) -> None:
        """TEST 19: Auto language switching through /chat -> speak_text & safe fallback."""
        synthesized_calls: list[tuple[str, str]] = []

        async def fake_synth_mp3(seg_text: str, voice: str) -> str:
            synthesized_calls.append((seg_text, voice))
            if voice == "ta-IN-PallaviNeural" and "simulate-unavailable" in seg_text:
                raise RuntimeError("Voice unavailable")
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                return tf.name

        class FakeMusic:
            _busy = False

            def load(self, _p: str) -> None:
                pass

            def play(self) -> None:
                self._busy = False

            def get_busy(self) -> bool:
                return False

            def stop(self) -> None:
                pass

            def unload(self) -> None:
                pass

        class FakeMixer:
            music = FakeMusic()

            def get_init(self) -> bool:
                return True

            def init(self) -> None:
                pass

            def quit(self) -> None:
                pass

        canned_turns = {
            "हिन्दी में AI समझाओ": ("AI का मतलब है मशीनों को सीखने की क्षमता देना।", "hi"),
            "தமிழில் AI பற்றி சொல்": ("AI என்பது கணினிகள் கற்றுக்கொள்ளும் திறன்.", "ta"),
            "ಕನ್ನಡದಲ್ಲಿ ಹೇಳು": ("AI ಎಂದರೆ ಕಂಪ್ಯೂಟರ್ ಕಲಿಯುವ ತಂತ್ರಜ್ಞಾನ.", "kn"),
            "മലയാളത്തിൽ പറയൂ": ("AI എന്നാൽ കമ്പ്യൂട്ടറുകൾ പഠിക്കുന്ന സാങ്കേതികവിദ്യയാണ്.", "ml"),
            "मराठीत सांग": ("AI म्हणजे संगणकांना शिकण्याची क्षमता देणे आहे.", "mr"),
            "বাংলায় বলো": ("AI হলো কম্পিউটারের শেখার ক্ষমতা।", "bn"),
            "తెలుగులో చెప్పు": ("AI అంటే కంప్యూటర్లు నేర్చుకునే టెక్నాలజీ.", "te"),
            "Explain in English": ("AI helps computers learn patterns from examples.", "en"),
        }

        def fake_llm(question: str, history=None, memory_context=None):
            reply, lang = canned_turns[question]
            return {
                "reply": reply,
                "language": lang,
                "mood": "happy",
                "action": "nod",
                "memory_updates": [],
                "llm_ms": 5.0,
            }

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test19.db"

            async def run_flow() -> None:
                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch("backend.core.orchestrator.is_wake_word_available", return_value=False),
                    patch("backend.core.orchestrator.generate_reply_with_memory", side_effect=fake_llm),
                    patch("backend.services.tts_service._synthesize_segment_mp3", side_effect=fake_synth_mp3),
                    patch("backend.services.tts_service.pygame.mixer", FakeMixer()),
                    patch.object(orchestrator, "_POST_SPEECH_COOLDOWN_SECONDS", 0.01),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._voice_session_active = False

                    for prompt_text, (expected_reply, expected_lang) in canned_turns.items():
                        resp = await routes.chat(routes.ChatRequest(message=prompt_text))
                        self.assertEqual(resp.reply, expected_reply)
                        self.assertEqual(resp.language, expected_lang)
                        if orchestrator._chat_tts_task is not None:
                            await asyncio.wait_for(orchestrator._chat_tts_task, timeout=1.0)

                    # Verify unmapped voice fallback (e.g. Odia script when list_voices lacks 'or').
                    with (
                        patch("backend.services.tts_service.edge_tts.list_voices", AsyncMock(return_value=[])),
                        patch.object(tts_service, "_voice_catalog_loaded", False),
                        patch.object(tts_service, "_dynamic_voice_cache", {}),
                    ):
                        res_or = await tts_service.speak_text("ନମସ୍କାର ବନ୍ଧୁ!", language="or")
                        self.assertTrue(res_or["success"])
                        self.assertTrue(res_or["fallback_used"])
                        self.assertEqual(res_or["voice"], "en-IN-NeerjaNeural")

                    # Verify runtime voice synthesis fallback if preferred voice errors.
                    res_retry = await tts_service.speak_text("simulate-unavailable வணக்கம்", language="ta")
                    self.assertTrue(res_retry["success"])
                    self.assertTrue(res_retry["fallback_used"])
                    self.assertEqual(res_retry["voice"], "en-IN-NeerjaNeural")

                    await orchestrator.shutdown_audio_sessions()

            asyncio.run(run_flow())

        used_voices = {v for _, v in synthesized_calls}
        for expected in (
            "hi-IN-SwaraNeural",
            "ta-IN-PallaviNeural",
            "kn-IN-SapnaNeural",
            "ml-IN-SobhanaNeural",
            "mr-IN-AarohiNeural",
            "bn-IN-TanishaaNeural",
            "te-IN-ShrutiNeural",
            "en-IN-NeerjaNeural",
        ):
            self.assertIn(expected, used_voices)

    def test_20_vercel_cloud_mode_tts_stt_and_sync_persistence(self) -> None:
        """TEST 20: Verify cloud-mode /status, /tts MP3 bytes, /stt transcription, and sync DB write."""
        import base64
        from dataclasses import replace
        from api.index import app as vercel_app

        self.assertEqual(vercel_app.title, settings.app_name)
        cloud_settings = replace(settings, cloud_mode=True)

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test20_cloud.db"

            async def run_flow() -> None:
                async def fake_cloud_mp3(text: str, voice: str) -> bytes:
                    return f"ID3-MP3:{voice}:{text}".encode("utf-8")

                with (
                    patch.object(memory_service, "get_database_path", return_value=db_path),
                    patch.object(routes, "settings", cloud_settings),
                    patch.object(orchestrator, "settings", cloud_settings),
                    patch.object(wake_word_service, "settings", cloud_settings),
                    patch.object(stt_service, "settings", cloud_settings),
                    patch.object(tts_service, "settings", cloud_settings),
                    patch(
                        "backend.core.orchestrator.generate_reply_with_memory",
                        return_value={
                            "reply": "నమస్తే! నేను ChatMover.",
                            "language": "te",
                            "mood": "happy",
                            "action": "nod",
                            "memory_updates": [],
                            "llm_ms": 8.0,
                        },
                    ),
                    patch("backend.services.tts_service._synthesize_bytes_mp3", side_effect=fake_cloud_mp3),
                    patch(
                        "backend.services.stt_service._transcribe_audio_bytes_sync",
                        return_value="no",
                    ),
                ):
                    orchestrator._memory_loaded = False
                    orchestrator._conversation_history.clear()
                    orchestrator._chat_tts_task = None
                    await orchestrator.initialize_memory()

                    status = routes.robot_status(after_id=0)
                    self.assertTrue(status.cloud_mode)
                    self.assertFalse(status.wake_word_available)

                    # Chat in cloud mode persists synchronously without starting pygame TTS tasks.
                    chat_resp = await routes.chat(routes.ChatRequest(message="Hi ChatMover", speak=True))
                    self.assertEqual(chat_resp.reply, "నమస్తే! నేను ChatMover.")
                    self.assertIsNone(orchestrator._chat_tts_task)
                    self.assertEqual(len(orchestrator._pending_db_tasks), 0)

                    history = await routes.history_list(limit=10)
                    self.assertEqual(len(history["messages"]), 2)

                    # /tts streams MP3 bytes directly for browser playback.
                    tts_resp = await routes.synthesize_tts(
                        routes.TTSRequest(text=chat_resp.reply, language=chat_resp.language)
                    )
                    self.assertEqual(tts_resp.media_type, "audio/mpeg")
                    self.assertEqual(tts_resp.headers.get("X-TTS-Voice"), "te-IN-ShrutiNeural")
                    self.assertIn(b"ID3-MP3:te-IN-ShrutiNeural", tts_resp.body)

                    # /stt transcribes uploaded browser audio and detects stop command.
                    encoded = base64.b64encode(b"RIFFfakeaudio").decode("ascii")
                    stt_resp = await routes.transcribe_browser_audio(
                        routes.STTRequest(audio_base64=encoded, mime_type="audio/webm")
                    )
                    self.assertTrue(stt_resp["success"])
                    self.assertEqual(stt_resp["transcription"], "no")
                    self.assertTrue(stt_resp["is_stop_command"])

                    with self.assertRaises(HTTPException) as bad_b64:
                        await routes.transcribe_browser_audio(
                            routes.STTRequest(audio_base64="not-valid-base64!!!", mime_type="audio/webm")
                        )
                    self.assertEqual(bad_b64.exception.status_code, 400)

            asyncio.run(run_flow())


if __name__ == "__main__":
    unittest.main()
