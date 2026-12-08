"""Day 10 verification tests: Automated Memory Compactor & Phase 1 Integration."""

import hashlib
import math
from pathlib import Path

from fastapi.testclient import TestClient

from aivera.core.app import create_app
from aivera.core.config import Settings
from aivera.memory.compactor import MemoryCompactor
from aivera.memory.database import EMBEDDING_DIM, LocalDatabase
from aivera.memory.store import HybridSQLiteMemoryStore


class DeterministicEmbedder:
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * EMBEDDING_DIM
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % EMBEDDING_DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_passage(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_memory_compactor_deduplicates_and_prunes_expired_cache(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "compact.db")
    store = HybridSQLiteMemoryStore(db, DeterministicEmbedder())
    compactor = MemoryCompactor(db, store)

    # Store duplicate memories with minor casing/whitespace differences
    store.remember("Amar wife er nam Fariha Mehrin.", category="family", language="banglish")
    store.remember("amar wife er   nam Fariha Mehrin.", category="family", language="banglish")
    store.remember("Preferred editor is VS Code.", category="preference", language="en")

    # Insert 1 expired and 1 active search_cache row
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO search_cache (query_hash, query_text, response_json, expires_at) "
            "VALUES ('h1', 'old query', '{}', datetime('now', '-1 hour'))"
        )
        conn.execute(
            "INSERT INTO search_cache (query_hash, query_text, response_json, expires_at) "
            "VALUES ('h2', 'fresh query', '{}', datetime('now', '+5 hours'))"
        )

    report = compactor.run()
    assert report.removed_duplicates == 1
    assert report.pruned_cache_rows == 1
    assert report.remaining_memories == 2

    # Hybrid recall still works cleanly after compaction
    hits = store.recall("Fariha Mehrin", top_k=2)
    assert len(hits) >= 1
    assert "Fariha Mehrin" in hits[0].content

    with db.connect() as conn:
        cache_count = conn.execute("SELECT COUNT(*) FROM search_cache").fetchone()[0]
        assert cache_count == 1


def test_memory_compact_endpoint(tmp_path: Path) -> None:
    cfg = Settings(aivera_data_dir=tmp_path)
    app = create_app(cfg, embedder=DeterministicEmbedder())
    app.state.memory_store.remember("Test fact", category="general")
    app.state.memory_store.remember("test   fact", category="general")

    with TestClient(app) as client:
        res = client.post("/memory/compact")
        assert res.status_code == 200
        body = res.json()
        assert body["removed_duplicates"] == 1
        assert body["remaining_memories"] == 1

