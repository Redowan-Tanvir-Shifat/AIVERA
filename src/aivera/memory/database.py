"""Local SQLite WAL database manager for A.I.V.E.R.A. (Stage 1: 512 GB SSD)."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import sqlite_vec

EMBEDDING_DIM = 384  # intfloat/multilingual-e5-small dimension

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS telemetry_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    pipeline TEXT NOT NULL,
    model TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ok',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    action_name TEXT NOT NULL,
    autonomy_level INTEGER NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS search_cache (
    query_hash TEXT PRIMARY KEY,
    query_text TEXT NOT NULL,
    response_json TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Tier 2 Hybrid Memory: Structured facts + FTS5 BM25 + sqlite-vec 384-d vectors
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    language TEXT NOT NULL DEFAULT 'en',
    importance INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    category,
    content='memories',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, category)
    VALUES (new.id, new.content, new.category);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, category)
    VALUES ('delete', old.id, old.content, old.category);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, category)
    VALUES ('delete', old.id, old.content, old.category);
    INSERT INTO memories_fts(rowid, content, category)
    VALUES (new.id, new.content, new.category);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
    memory_id INTEGER PRIMARY KEY,
    embedding FLOAT[{EMBEDDING_DIM}] distance_metric=cosine
);

-- Step 2 Combined Banglish Learning Engine (4 Fast Local Buckets)
CREATE TABLE IF NOT EXISTS banglish_lexicon (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    variant TEXT NOT NULL UNIQUE,
    phonetic_key TEXT NOT NULL,
    canonical TEXT NOT NULL,
    meaning TEXT NOT NULL,
    intent_hint TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'verified',
    occurrences INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS learning_corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_phrase TEXT NOT NULL UNIQUE,
    phonetic_phrase TEXT NOT NULL,
    true_meaning TEXT NOT NULL,
    correct_intent TEXT NOT NULL DEFAULT 'general_chat',
    hit_count INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS banglish_examples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_text TEXT NOT NULL,
    assistant_reply TEXT NOT NULL,
    intent TEXT NOT NULL DEFAULT 'general_chat',
    urgency TEXT NOT NULL DEFAULT 'normal',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS banglish_examples_fts USING fts5(
    user_text,
    intent,
    content='banglish_examples',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS banglish_examples_ai AFTER INSERT ON banglish_examples BEGIN
    INSERT INTO banglish_examples_fts(rowid, user_text, intent)
    VALUES (new.id, new.user_text, new.intent);
END;

CREATE TRIGGER IF NOT EXISTS banglish_examples_ad AFTER DELETE ON banglish_examples BEGIN
    INSERT INTO banglish_examples_fts(banglish_examples_fts, rowid, user_text, intent)
    VALUES ('delete', old.id, old.user_text, old.intent);
END;

CREATE INDEX IF NOT EXISTS idx_telemetry_created ON telemetry_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
CREATE INDEX IF NOT EXISTS idx_lexicon_phonetic ON banglish_lexicon(phonetic_key);
CREATE INDEX IF NOT EXISTS idx_lexicon_status ON banglish_lexicon(status);
"""


class LocalDatabase:
    """Thread-safe SQLite WAL + sqlite-vec connection factory and schema initializer."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a WAL-configured SQLite connection with sqlite-vec loaded."""
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def connect_fast(self) -> Iterator[sqlite3.Connection]:
        """Yield a fast SQLite connection without loading sqlite-vec DLL (for FTS5/SQL)."""
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
