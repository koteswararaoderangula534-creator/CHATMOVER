"""Persistent layered SQLite conversation & personal memory for ChatMover.

Provides:
- Complete conversation archive with session IDs, timestamps, source, and FTS5 index
- Long-term personal facts/preferences/projects with updates & secret filtering
- Session summaries for "continue where we stopped" and older project references
- Fast FTS5 + indexed retrieval without loading the entire database
- Safe initialization, automatic corruption backup/recovery, and confirmed clearing
"""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import re
import shutil
import sqlite3
import threading
import time
from typing import Any

from backend.config.settings import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_db_lock = threading.Lock()

VALID_MEMORY_CATEGORIES: tuple[str, ...] = (
    "identity",
    "preference",
    "goal",
    "interest",
    "project",
    "decision",
    "learning",
    "plan",
    "fact",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z]{16,}\b"),
    re.compile(r"\b(?:api[_\s-]?key|password|secret[_\s-]?key|access[_\s-]?token)\s*(?:is|=|:)\s*\S+", re.IGNORECASE),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "what", "when", "where", "which",
        "who", "why", "how", "are", "was", "were", "have", "has", "had", "did", "does",
        "about", "from", "into", "your", "you", "our", "yesterday", "today", "earlier",
        "last", "week", "month", "year", "before", "continue", "stopped", "discussed",
        "remember", "please", "tell", "buddy", "can", "could", "would", "should",
    }
)


def get_database_path() -> Path:
    """Return the resolved Path to the SQLite database file."""
    return Path(settings.database_path)


def _contains_secret(text: str) -> bool:
    """Return True if text appears to contain an API key, password, or secret."""
    if not text:
        return False
    if settings.gemini_api_key and settings.gemini_api_key in text:
        return True
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode and safe timeout."""
    target = db_path or get_database_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn
    except Exception:
        conn.close()
        raise


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Return the set of column names for an existing SQLite table."""
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row["name"]) for row in rows}


def _create_schema(conn: sqlite3.Connection) -> None:
    """Create tables, FTS5 virtual tables, sync triggers, and indexes safely."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL DEFAULT 'default',
            role TEXT NOT NULL CHECK (role IN ('user', 'model')),
            content TEXT NOT NULL,
            mood TEXT NOT NULL DEFAULT 'neutral',
            source TEXT NOT NULL DEFAULT 'text',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        )
        """
    )

    # Migrate earlier Stage tables seamlessly if columns were added later.
    msg_cols = _table_columns(conn, "conversation_messages")
    if "session_id" not in msg_cols:
        conn.execute("ALTER TABLE conversation_messages ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'")
    if "metadata_json" not in msg_cols:
        conn.execute("ALTER TABLE conversation_messages ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'")

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_session_id ON conversation_messages(session_id, id DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_created_at ON conversation_messages(created_at DESC)"
    )

    fts_existed = bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_messages_fts'"
        ).fetchone()
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS conversation_messages_fts
        USING fts5(content, content='conversation_messages', content_rowid='id', tokenize='unicode61')
        """
    )
    conn.executescript(
        """
        CREATE TRIGGER IF NOT EXISTS trg_messages_ai AFTER INSERT ON conversation_messages BEGIN
            INSERT INTO conversation_messages_fts(rowid, content) VALUES (new.id, new.content);
        END;
        CREATE TRIGGER IF NOT EXISTS trg_messages_ad AFTER DELETE ON conversation_messages BEGIN
            INSERT INTO conversation_messages_fts(conversation_messages_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
        END;
        CREATE TRIGGER IF NOT EXISTS trg_messages_au AFTER UPDATE ON conversation_messages BEGIN
            INSERT INTO conversation_messages_fts(conversation_messages_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
            INSERT INTO conversation_messages_fts(rowid, content) VALUES (new.id, new.content);
        END;
        """
    )
    if not fts_existed:
        conn.execute("INSERT INTO conversation_messages_fts(conversation_messages_fts) VALUES('rebuild')")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS long_term_memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_key TEXT NOT NULL UNIQUE,
            category TEXT NOT NULL DEFAULT 'fact',
            content TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 1.0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ltm_category_updated ON long_term_memories(category, updated_at DESC)"
    )

    ltm_fts_existed = bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='long_term_memories_fts'"
        ).fetchone()
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS long_term_memories_fts
        USING fts5(memory_key, category, content, content='long_term_memories', content_rowid='id', tokenize='unicode61')
        """
    )
    conn.executescript(
        """
        CREATE TRIGGER IF NOT EXISTS trg_ltm_ai AFTER INSERT ON long_term_memories BEGIN
            INSERT INTO long_term_memories_fts(rowid, memory_key, category, content)
            VALUES (new.id, new.memory_key, new.category, new.content);
        END;
        CREATE TRIGGER IF NOT EXISTS trg_ltm_ad AFTER DELETE ON long_term_memories BEGIN
            INSERT INTO long_term_memories_fts(long_term_memories_fts, rowid, memory_key, category, content)
            VALUES ('delete', old.id, old.memory_key, old.category, old.content);
        END;
        CREATE TRIGGER IF NOT EXISTS trg_ltm_au AFTER UPDATE ON long_term_memories BEGIN
            INSERT INTO long_term_memories_fts(long_term_memories_fts, rowid, memory_key, category, content)
            VALUES ('delete', old.id, old.memory_key, old.category, old.content);
            INSERT INTO long_term_memories_fts(rowid, memory_key, category, content)
            VALUES (new.id, new.memory_key, new.category, new.content);
        END;
        """
    )
    if not ltm_fts_existed:
        conn.execute("INSERT INTO long_term_memories_fts(long_term_memories_fts) VALUES('rebuild')")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL UNIQUE,
            topic TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL,
            message_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_summaries_updated ON session_summaries(updated_at DESC)"
    )


def _recover_corrupted_db(target: Path) -> None:
    """Back up a corrupted SQLite file so a clean database can be recreated."""
    if not target.exists():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = target.with_name(f"{target.stem}.corrupt.{stamp}.bak")
    try:
        shutil.move(str(target), str(backup_path))
        logger.error("Corrupted database moved to backup: %s", backup_path.name)
    except OSError as exc:
        logger.error("Failed to back up corrupted database (%s)", type(exc).__name__)


def init_db(db_path: Path | None = None) -> bool:
    """Initialize SQLite schema and recover automatically if database file is corrupted."""
    target = db_path or get_database_path()
    with _db_lock:
        try:
            with closing(_connect(target)) as conn:
                check_row = conn.execute("PRAGMA quick_check").fetchone()
                if check_row and str(check_row[0]).lower() != "ok":
                    raise sqlite3.DatabaseError("SQLite integrity check failed.")
                _create_schema(conn)
                conn.commit()
            return True
        except sqlite3.DatabaseError as exc:
            logger.error("SQLite database error (%s); attempting safe recovery.", type(exc).__name__)
            _recover_corrupted_db(target)
            try:
                with closing(_connect(target)) as conn:
                    _create_schema(conn)
                    conn.commit()
                return True
            except sqlite3.Error as inner_exc:
                logger.error("Database recovery failed (%s)", type(inner_exc).__name__)
                return False
        except (sqlite3.Error, OSError) as exc:
            logger.error("Failed to initialize SQLite database (%s)", type(exc).__name__)
            return False


def backup_database(dest_path: Path | None = None, db_path: Path | None = None) -> Path | None:
    """Create a safe online SQLite backup copy and return its Path."""
    source = db_path or get_database_path()
    if not source.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    target = dest_path or source.with_name(f"{source.stem}.backup.{stamp}.db")
    target.parent.mkdir(parents=True, exist_ok=True)
    with _db_lock:
        try:
            with closing(_connect(source)) as src_conn, closing(sqlite3.connect(target)) as dst_conn:
                src_conn.backup(dst_conn)
            return target
        except sqlite3.Error as exc:
            logger.error("SQLite backup failed (%s)", type(exc).__name__)
            return None


def _update_session_summary_in_conn(
    conn: sqlite3.Connection,
    session_id: str,
    user_text: str,
    model_text: str,
    timestamp: str,
) -> None:
    """Incrementally update compact session summary without extra API calls."""
    row = conn.execute(
        "SELECT topic, summary, message_count FROM session_summaries WHERE session_id = ?",
        (session_id,),
    ).fetchone()

    short_user = " ".join(user_text.split())[:140]
    short_model = " ".join(model_text.split())[:140]
    snippet = f"User: {short_user} -> Assistant: {short_model}"

    if row is None:
        conn.execute(
            """
            INSERT INTO session_summaries (session_id, topic, summary, message_count, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, short_user[:80], snippet, 2, timestamp),
        )
        return

    existing_parts = [p.strip() for p in str(row["summary"] or "").split(" | ") if p.strip()]
    existing_parts.append(snippet)
    compact_summary = " | ".join(existing_parts[-4:])
    topic = str(row["topic"] or short_user[:80])
    msg_count = int(row["message_count"] or 0) + 2

    conn.execute(
        """
        UPDATE session_summaries
        SET topic = ?, summary = ?, message_count = ?, updated_at = ?
        WHERE session_id = ?
        """,
        (topic, compact_summary, msg_count, timestamp, session_id),
    )


def save_turn(
    user_text: str,
    model_text: str,
    mood: str = "neutral",
    source: str = "text",
    session_id: str = "default",
    metadata: dict[str, Any] | None = None,
    created_at: str | None = None,
    db_path: Path | None = None,
) -> bool:
    """Persist one completed (user, model) pair with session ID, metadata, and timestamp."""
    clean_user = (user_text or "").strip()
    clean_model = (model_text or "").strip()
    if not clean_user or not clean_model:
        return False

    if _contains_secret(clean_user) or _contains_secret(clean_model):
        logger.warning("Skipped saving message containing potential secret/API key.")
        return False

    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    safe_mood = (mood or "neutral").strip() or "neutral"
    safe_source = (source or "text").strip() or "text"
    safe_session = (session_id or "default").strip() or "default"
    meta_str = json.dumps(metadata or {}, ensure_ascii=False)

    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                conn.execute(
                    """
                    INSERT INTO conversation_messages
                        (session_id, role, content, mood, source, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (safe_session, "user", clean_user, "neutral", safe_source, "{}", timestamp),
                )
                conn.execute(
                    """
                    INSERT INTO conversation_messages
                        (session_id, role, content, mood, source, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (safe_session, "model", clean_model, safe_mood, safe_source, meta_str, timestamp),
                )
                _update_session_summary_in_conn(conn, safe_session, clean_user, clean_model, timestamp)
                conn.commit()
            return True
        except sqlite3.Error as exc:
            logger.error("Failed to save conversation turn (%s)", type(exc).__name__)
            return False


def _upsert_memory_in_conn(
    conn: sqlite3.Connection,
    memory_key: str,
    content: str,
    category: str = "fact",
    confidence: float = 1.0,
    now: str | None = None,
) -> bool:
    """Insert or update a normalized long-term memory inside an existing SQLite transaction."""
    clean_content = " ".join((content or "").split()).strip()
    if not clean_content or _contains_secret(clean_content):
        return False

    norm_key = re.sub(r"[^a-z0-9:_]+", "_", (memory_key or "").lower()).strip("_")
    if not norm_key:
        norm_key = re.sub(r"[^a-z0-9]+", "_", clean_content.lower())[:48].strip("_") or "fact"

    safe_cat = category.strip().lower() if isinstance(category, str) else "fact"
    if safe_cat not in VALID_MEMORY_CATEGORIES:
        safe_cat = "fact"

    stamp = now or datetime.now(timezone.utc).isoformat()
    safe_conf = max(0.0, min(1.0, float(confidence)))

    conn.execute(
        """
        INSERT INTO long_term_memories
            (memory_key, category, content, confidence, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(memory_key) DO UPDATE SET
            category = excluded.category,
            content = excluded.content,
            confidence = excluded.confidence,
            updated_at = excluded.updated_at
        """,
        (norm_key, safe_cat, clean_content, safe_conf, stamp, stamp),
    )
    return True


def upsert_memory(
    memory_key: str,
    content: str,
    category: str = "fact",
    confidence: float = 1.0,
    db_path: Path | None = None,
) -> bool:
    """Insert or update a long-term personal memory cleanly by normalized key."""
    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                ok = _upsert_memory_in_conn(
                    conn=conn,
                    memory_key=memory_key,
                    content=content,
                    category=category,
                    confidence=confidence,
                )
                if ok:
                    conn.commit()
                return ok
        except sqlite3.Error as exc:
            logger.error("Failed to upsert long-term memory (%s)", type(exc).__name__)
            return False


def update_memory_by_id(
    memory_id: int,
    content: str,
    category: str | None = None,
    db_path: Path | None = None,
) -> bool:
    """Update an existing long-term memory entry by ID."""
    clean_content = " ".join((content or "").split()).strip()
    if not clean_content or _contains_secret(clean_content):
        return False

    now = datetime.now(timezone.utc).isoformat()
    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                if category and category.strip().lower() in VALID_MEMORY_CATEGORIES:
                    cur = conn.execute(
                        "UPDATE long_term_memories SET content = ?, category = ?, updated_at = ? WHERE id = ?",
                        (clean_content, category.strip().lower(), now, memory_id),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE long_term_memories SET content = ?, updated_at = ? WHERE id = ?",
                        (clean_content, now, memory_id),
                    )
                conn.commit()
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            logger.error("Failed to update memory %s (%s)", memory_id, type(exc).__name__)
            return False


def delete_memory_by_id(memory_id: int, db_path: Path | None = None) -> bool:
    """Delete a specific long-term memory entry by ID."""
    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                cur = conn.execute("DELETE FROM long_term_memories WHERE id = ?", (memory_id,))
                conn.commit()
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            logger.error("Failed to delete memory %s (%s)", memory_id, type(exc).__name__)
            return False


def extract_rule_based_memories(user_text: str) -> list[dict[str, str]]:
    """Fast deterministic fallback extractor for explicit personal facts & projects."""
    text = " ".join((user_text or "").split()).strip()
    if not text or _contains_secret(text) or text.endswith("?"):
        return []

    extracted: list[dict[str, str]] = []

    patterns: list[tuple[re.Pattern[str], str, str]] = [
        (re.compile(r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z\s]{1,30})", re.IGNORECASE), "user_identity:name", "identity"),
        (re.compile(r"నా\s*పేరు\s+([^\.,!\?]{2,30})"), "user_identity:name", "identity"),
        (re.compile(r"\b(?:remember that|please remember|remember this)\s+(.{4,180})", re.IGNORECASE), "explicit_fact", "fact"),
        (re.compile(r"\b(?:my goal is|i want to become|i aim to)\s+(.{4,140})", re.IGNORECASE), "user_goal", "goal"),
        (re.compile(r"\b(?:my ongoing project is|my project is|i am building|i am developing)\s+(.{4,140})", re.IGNORECASE), "ongoing_project", "project"),
        (re.compile(r"\b(?:i prefer|my favorite|i like learning in)\s+(.{3,120})", re.IGNORECASE), "user_preference", "preference"),
        (re.compile(r"\b(?:i decided to|we decided to)\s+(.{4,140})", re.IGNORECASE), "important_decision", "decision"),
    ]

    for pattern, base_key, category in patterns:
        match = pattern.search(text)
        if not match:
            continue
        value = match.group(1).strip(" .!?,")
        if not value:
            continue
        if base_key == "user_identity:name":
            extracted.append({"key": base_key, "category": category, "content": f"User's name is {value}."})
        elif base_key == "explicit_fact":
            slug = re.sub(r"[^a-z0-9]+", "_", value.lower())[:28].strip("_") or "note"
            extracted.append({"key": f"fact:{slug}", "category": "fact", "content": value})
        elif base_key == "ongoing_project":
            extracted.append({"key": "project:primary", "category": "project", "content": f"User's ongoing project: {value}."})
        else:
            slug = re.sub(r"[^a-z0-9]+", "_", value.lower())[:24].strip("_") or "item"
            extracted.append({"key": f"{category}:{slug}", "category": category, "content": text[:200]})

    return extracted


def save_extracted_memories(
    memories: list[dict[str, Any]],
    db_path: Path | None = None,
) -> int:
    """Persist a batch of extracted memory updates in one transaction; returns count saved."""
    if not memories:
        return 0
    saved = 0
    now = datetime.now(timezone.utc).isoformat()
    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                for item in memories:
                    if not isinstance(item, dict):
                        continue
                    key = str(item.get("key") or item.get("memory_key") or "").strip()
                    content = str(item.get("content") or "").strip()
                    category = str(item.get("category") or "fact").strip().lower()
                    if content and _upsert_memory_in_conn(conn, key, content, category=category, now=now):
                        saved += 1
                if saved:
                    conn.commit()
        except sqlite3.Error as exc:
            logger.error("Failed to batch-save extracted memories (%s)", type(exc).__name__)
            return 0
    return saved


def persist_turn_bundle(
    user_text: str,
    model_text: str,
    mood: str = "neutral",
    source: str = "text",
    session_id: str = "default",
    metadata: dict[str, Any] | None = None,
    memories: list[dict[str, Any]] | None = None,
    created_at: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Save turn, session summary, and extracted memories in a single SQLite transaction."""
    started = time.perf_counter()
    clean_user = (user_text or "").strip()
    clean_model = (model_text or "").strip()
    if not clean_user or not clean_model:
        return {"saved": False, "memories_saved": 0, "db_ms": 0.0}

    if _contains_secret(clean_user) or _contains_secret(clean_model):
        logger.warning("Skipped saving message containing potential secret/API key.")
        return {"saved": False, "memories_saved": 0, "db_ms": 0.0}

    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    safe_mood = (mood or "neutral").strip() or "neutral"
    safe_source = (source or "text").strip() or "text"
    safe_session = (session_id or "default").strip() or "default"
    meta_str = json.dumps(metadata or {}, ensure_ascii=False)
    memories_saved = 0

    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                conn.execute(
                    """
                    INSERT INTO conversation_messages
                        (session_id, role, content, mood, source, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (safe_session, "user", clean_user, "neutral", safe_source, "{}", timestamp),
                )
                conn.execute(
                    """
                    INSERT INTO conversation_messages
                        (session_id, role, content, mood, source, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (safe_session, "model", clean_model, safe_mood, safe_source, meta_str, timestamp),
                )
                _update_session_summary_in_conn(conn, safe_session, clean_user, clean_model, timestamp)

                for item in memories or []:
                    if not isinstance(item, dict):
                        continue
                    key = str(item.get("key") or item.get("memory_key") or "").strip()
                    content = str(item.get("content") or "").strip()
                    category = str(item.get("category") or "fact").strip().lower()
                    if content and _upsert_memory_in_conn(conn, key, content, category=category, now=timestamp):
                        memories_saved += 1

                conn.commit()
            db_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return {"saved": True, "memories_saved": memories_saved, "db_ms": db_ms}
        except sqlite3.Error as exc:
            db_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.error("Failed to persist turn bundle (%s)", type(exc).__name__)
            return {"saved": False, "memories_saved": 0, "db_ms": db_ms}


def _build_fts_query(query: str) -> str:
    """Build a safe OR-joined FTS5 query preserving English, Indic, and international scripts."""
    tokens = re.findall(r"[^\s\.,!?;:\"'()\[\]{}<>/\\|`~@#$%^&*+=_\-।॥،؟。、！？“”‘’]{2,}", query or "")
    filtered = [tok for tok in tokens if tok.lower() not in _STOPWORDS]
    unique = list(dict.fromkeys(filtered))[:8]
    if not unique:
        return ""
    return " OR ".join(f'"{tok}"' for tok in unique)


def _detect_temporal_bounds(query: str) -> tuple[str, str] | None:
    """Detect simple relative time phrases ('yesterday', 'last week', 'last month')."""
    lowered = (query or "").lower()
    now = datetime.now(timezone.utc)

    if "yesterday" in lowered or "నిన్న" in lowered:
        start = (now - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
        end = now
        return start.isoformat(), end.isoformat()
    if "last week" in lowered:
        return (now - timedelta(days=10)).isoformat(), now.isoformat()
    if "last month" in lowered:
        return (now - timedelta(days=35)).isoformat(), now.isoformat()
    if "last year" in lowered or "months ago" in lowered or "years ago" in lowered:
        return (now - timedelta(days=400)).isoformat(), now.isoformat()
    return None


def search_conversations(
    query: str,
    limit: int = 12,
    exclude_recent_ids: int = 0,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Search historical conversations efficiently via SQLite FTS5 (with safe LIKE fallback)."""
    clean_query = (query or "").strip()
    if not clean_query or limit <= 0:
        return []

    fts_expr = _build_fts_query(clean_query)
    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                max_id_row = conn.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM conversation_messages").fetchone()
                max_id = int(max_id_row["max_id"]) if max_id_row else 0
                id_cutoff = max(0, max_id - exclude_recent_ids) if exclude_recent_ids > 0 else max_id + 1

                rows: list[sqlite3.Row] = []
                if fts_expr:
                    rows = conn.execute(
                        """
                        SELECT m.id, m.session_id, m.role, m.content, m.mood, m.source, m.created_at
                        FROM conversation_messages_fts f
                        JOIN conversation_messages m ON m.id = f.rowid
                        WHERE conversation_messages_fts MATCH ?
                          AND m.id <= ?
                        ORDER BY bm25(conversation_messages_fts), m.id DESC
                        LIMIT ?
                        """,
                        (fts_expr, id_cutoff, limit),
                    ).fetchall()

                if not rows:
                    like_term = f"%{clean_query[:60]}%"
                    rows = conn.execute(
                        """
                        SELECT id, session_id, role, content, mood, source, created_at
                        FROM conversation_messages
                        WHERE content LIKE ? AND id <= ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (like_term, id_cutoff, limit),
                    ).fetchall()
        except sqlite3.Error as exc:
            logger.error("Conversation FTS search failed (%s)", type(exc).__name__)
            return []

    return [
        {
            "id": row["id"],
            "session_id": row["session_id"],
            "role": row["role"],
            "text": row["content"],
            "mood": row["mood"],
            "source": row["source"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_all_memories(limit: int = 50, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return stored long-term personal memories ordered by most recently updated."""
    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                rows = conn.execute(
                    """
                    SELECT id, memory_key, category, content, confidence, created_at, updated_at
                    FROM long_term_memories
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.error("Failed to fetch long-term memories (%s)", type(exc).__name__)
            return []

    return [dict(row) for row in rows]


def retrieve_memory_context(
    query: str,
    exclude_recent_messages: int = 10,
    max_facts: int = 6,
    max_archive_matches: int = 4,
    max_summaries: int = 2,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Retrieve compact layered context (facts, archive FTS matches, summaries) quickly."""
    started = time.perf_counter()
    fts_expr = _build_fts_query(query)
    temporal_bounds = _detect_temporal_bounds(query)

    facts: list[dict[str, Any]] = []
    archive_matches: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                # Layer C: Core personal facts (identity/project/goal) + FTS-matched facts.
                core_rows = conn.execute(
                    """
                    SELECT id, memory_key, category, content, updated_at
                    FROM long_term_memories
                    WHERE category IN ('identity', 'project', 'goal', 'preference')
                    ORDER BY updated_at DESC
                    LIMIT 4
                    """
                ).fetchall()
                seen_fact_ids: set[int] = set()
                for row in core_rows:
                    seen_fact_ids.add(row["id"])
                    facts.append(dict(row))

                if fts_expr:
                    matched_facts = conn.execute(
                        """
                        SELECT l.id, l.memory_key, l.category, l.content, l.updated_at
                        FROM long_term_memories_fts f
                        JOIN long_term_memories l ON l.id = f.rowid
                        WHERE long_term_memories_fts MATCH ?
                        ORDER BY bm25(long_term_memories_fts), l.updated_at DESC
                        LIMIT ?
                        """,
                        (fts_expr, max_facts),
                    ).fetchall()
                    for row in matched_facts:
                        if row["id"] not in seen_fact_ids and len(facts) < max_facts:
                            seen_fact_ids.add(row["id"])
                            facts.append(dict(row))

                if len(facts) < max_facts:
                    extra_facts = conn.execute(
                        """
                        SELECT id, memory_key, category, content, updated_at
                        FROM long_term_memories
                        ORDER BY updated_at DESC
                        LIMIT ?
                        """,
                        (max_facts,),
                    ).fetchall()
                    for row in extra_facts:
                        if row["id"] not in seen_fact_ids and len(facts) < max_facts:
                            seen_fact_ids.add(row["id"])
                            facts.append(dict(row))

                # Layer D: Searchable historical archive (never loading the entire DB).
                max_id_row = conn.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM conversation_messages").fetchone()
                max_id = int(max_id_row["max_id"]) if max_id_row else 0
                id_cutoff = max(0, max_id - exclude_recent_messages)

                if id_cutoff > 0:
                    seen_msg_ids: set[int] = set()
                    raw_matches: list[dict[str, Any]] = []
                    if fts_expr:
                        fts_rows = conn.execute(
                            """
                            SELECT m.id, m.session_id, m.role, m.content, m.created_at
                            FROM conversation_messages_fts f
                            JOIN conversation_messages m ON m.id = f.rowid
                            WHERE conversation_messages_fts MATCH ?
                              AND m.id <= ?
                            ORDER BY bm25(conversation_messages_fts), m.id DESC
                            LIMIT ?
                            """,
                            (fts_expr, id_cutoff, max_archive_matches),
                        ).fetchall()
                        for row in fts_rows:
                            seen_msg_ids.add(row["id"])
                            raw_matches.append(dict(row))

                    if temporal_bounds and len(raw_matches) < max_archive_matches:
                        t_start, t_end = temporal_bounds
                        t_rows = conn.execute(
                            """
                            SELECT id, session_id, role, content, created_at
                            FROM conversation_messages
                            WHERE created_at BETWEEN ? AND ? AND id <= ?
                            ORDER BY id DESC
                            LIMIT ?
                            """,
                            (t_start, t_end, id_cutoff, max_archive_matches - len(raw_matches)),
                        ).fetchall()
                        for row in t_rows:
                            if row["id"] not in seen_msg_ids:
                                seen_msg_ids.add(row["id"])
                                raw_matches.append(dict(row))

                    # Pair each matched turn with its adjacent partner in the same session
                    # so retrieving a past question also surfaces its answer (and vice versa).
                    for item in raw_matches:
                        if item["role"] == "user":
                            partner = conn.execute(
                                """
                                SELECT id, role, content
                                FROM conversation_messages
                                WHERE session_id = ? AND id > ? AND role = 'model'
                                ORDER BY id ASC
                                LIMIT 1
                                """,
                                (item["session_id"], item["id"]),
                            ).fetchone()
                            if partner and partner["id"] not in seen_msg_ids:
                                seen_msg_ids.add(partner["id"])
                                item["content"] = f"User: {item['content']} | Assistant: {partner['content']}"
                        elif item["role"] == "model":
                            partner = conn.execute(
                                """
                                SELECT id, role, content
                                FROM conversation_messages
                                WHERE session_id = ? AND id < ? AND role = 'user'
                                ORDER BY id DESC
                                LIMIT 1
                                """,
                                (item["session_id"], item["id"]),
                            ).fetchone()
                            if partner and partner["id"] not in seen_msg_ids:
                                seen_msg_ids.add(partner["id"])
                                item["content"] = f"User: {partner['content']} | Assistant: {item['content']}"
                        archive_matches.append(item)

                # Layer E: Recent session summaries for "continue where we stopped" / "that project".
                sum_rows = conn.execute(
                    """
                    SELECT session_id, topic, summary, message_count, updated_at
                    FROM session_summaries
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (max_summaries,),
                ).fetchall()
                summaries = [dict(row) for row in sum_rows]
        except sqlite3.Error as exc:
            logger.error("Memory retrieval error (%s)", type(exc).__name__)

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "facts": facts,
        "archive_matches": archive_matches,
        "session_summaries": summaries,
        "retrieval_ms": elapsed_ms,
    }


def load_recent_pairs(
    max_pairs: int = 5,
    db_path: Path | None = None,
) -> list[tuple[str, str]]:
    """Load the most recent complete (user, model) pairs in chronological order."""
    if max_pairs <= 0:
        return []

    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                rows = conn.execute(
                    """
                    SELECT role, content
                    FROM conversation_messages
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (max_pairs * 2 + 4,),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.error("Failed to load recent conversation pairs (%s)", type(exc).__name__)
            return []

    chronological = list(reversed(rows))
    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None

    for row in chronological:
        role = row["role"]
        content = str(row["content"] or "").strip()
        if not content:
            continue
        if role == "user":
            pending_user = content
        elif role == "model" and pending_user is not None:
            pairs.append((pending_user, content))
            pending_user = None

    return pairs[-max_pairs:]


def get_recent_messages(
    limit: int = 20,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return recent saved messages in chronological order for UI display."""
    if limit <= 0:
        return []

    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                rows = conn.execute(
                    """
                    SELECT id, session_id, role, content, mood, source, created_at
                    FROM conversation_messages
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.error("Failed to fetch conversation messages (%s)", type(exc).__name__)
            return []

    return [
        {
            "id": row["id"],
            "session_id": row["session_id"],
            "role": row["role"],
            "text": row["content"],
            "mood": row["mood"],
            "source": row["source"],
            "created_at": row["created_at"],
        }
        for row in reversed(rows)
    ]


def clear_memory(
    scope: str = "all",
    confirm: bool = False,
    db_path: Path | None = None,
) -> bool:
    """Safely clear selected SQLite memory only when confirm=True."""
    if not confirm:
        logger.warning("Refused to clear SQLite memory without explicit confirmation.")
        return False

    clean_scope = (scope or "all").strip().lower()
    if clean_scope not in ("archive", "facts", "all"):
        return False

    with _db_lock:
        try:
            with closing(_connect(db_path)) as conn:
                if clean_scope in ("archive", "all"):
                    conn.execute("DELETE FROM conversation_messages")
                    conn.execute("DELETE FROM session_summaries")
                if clean_scope in ("facts", "all"):
                    conn.execute("DELETE FROM long_term_memories")
                conn.commit()
            return True
        except sqlite3.Error as exc:
            logger.error("Failed to clear SQLite conversation memory (%s)", type(exc).__name__)
            return False
