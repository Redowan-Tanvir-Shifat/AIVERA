"""Day 4 verification tests: Hybrid Memory (sqlite-vec + FTS5 + RRF) & Brain injection."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from aivera.core.app import create_app
from aivera.core.config import Settings
from aivera.memory.database import EMBEDDING_DIM, LocalDatabase
from aivera.memory.store import HybridSQLiteMemoryStore


class DeterministicTestEmbedder:
    """Fast 384-d deterministic embedder for offline unit tests (0 network needed)."""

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


def test_sqlite_vec_loaded_and_hybrid_rrf_recall(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "mem.db")
    store = HybridSQLiteMemoryStore(db, DeterministicTestEmbedder())

    m1 = store.remember(
        "My preferred stack is Next.js, FastAPI, and PostgreSQL.",
        category="preference",
        language="en",
    )
    m2 = store.remember(
        "Rahim bhai er bKash number hocche 01700000000, invoice kal 5pm.",
        category="contact",
        language="banglish",
    )
    m3 = store.remember(
        "Favorite movie genre is sci-fi thriller.",
        category="preference",
        language="en",
    )

    assert store.stats()["total_memories"] == 3
    assert m1.id != m2.id != m3.id

    # Exact Banglish / proper-noun recall via FTS5 + vector RRF
    hits_banglish = store.recall("Rahim bKash invoice", top_k=2)
    assert hits_banglish
    assert "Rahim bhai" in hits_banglish[0].content

    # Semantic/token recall across preferences
    hits_stack = store.recall("What tech stack FastAPI do I prefer?", top_k=2)
    assert hits_stack
    assert "FastAPI" in hits_stack[0].content

    # Forget by matching query
    removed = store.forget_matching("sci-fi thriller")
    assert removed == 1
    assert store.stats()["total_memories"] == 2


def test_brain_injects_recalled_memories_into_prompt(tmp_path: Path) -> None:
    cfg = Settings(aivera_data_dir=tmp_path, gemini_api_key="test-key", groq_api_key="")
    embedder = DeterministicTestEmbedder()
    app = create_app(cfg, embedder=embedder)

    # Pre-seed a long-term memory
    app.state.memory_store.remember("User works as a Full-Stack Engineer in Dhaka.", category="profile")

    captured_system_blocks: list[str] = []

    async def fake_acompletion(**kwargs):
        for msg in kwargs["messages"]:
            if msg["role"] == "system":
                captured_system_blocks.append(msg["content"])
        return SimpleNamespace(
            model="gemini-flash-latest",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"reply": "Dhaka tech jobs loaded!", "language": "en", "intent": "jobs"}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=60, completion_tokens=15),
        )

    with patch("aivera.brain.orchestrator.litellm.acompletion", side_effect=fake_acompletion):
        with TestClient(app) as client:
            stats = client.get("/memory/stats").json()
            assert stats["total_memories"] == 1

            with client.websocket_connect("/ws/console") as ws:
                ws.receive_json()
                ws.send_json({"text": "Find Full-Stack jobs in Dhaka"})
                reply = ws.receive_json()
                assert reply["type"] == "reply"

    assert any("Full-Stack Engineer in Dhaka" in block for block in captured_system_blocks)


def test_auto_memorize_replaces_stale_fact_and_persists_habit(tmp_path: Path) -> None:
    import asyncio

    cfg = Settings(aivera_data_dir=tmp_path, gemini_api_key="test-key", groq_api_key="")
    embedder = DeterministicTestEmbedder()
    app = create_app(cfg, embedder=embedder)

    app.state.memory_store.remember("User name is Ridwan.", category="contact")

    async def fake_acompletion(**kwargs):
        return SimpleNamespace(
            model="gemini-flash-latest",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"reply": "Understood, Redowan. I will keep updates concise.", '
                            '"language": "en", "intent": "preference", '
                            '"memory_facts": ['
                            '{"fact": "User name is Redowan.", "category": "contact", "replaces": "Ridwan"}, '
                            '{"fact": "User prefers concise updates.", "category": "habit", "replaces": ""}'
                            ']}'
                        )
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=25),
        )

    with patch("aivera.brain.orchestrator.litellm.acompletion", side_effect=fake_acompletion):
        async def _run():
            await app.state.brain.think("s1", "My name is Redowan, keep updates concise.", "ev1")
            await app.state.brain.flush_learning()

        asyncio.run(_run())

    core = [m.content for m in app.state.memory_store.list_core(limit=10)]
    assert "User name is Redowan." in core
    assert "User prefers concise updates." in core
    assert "User name is Ridwan." not in core

