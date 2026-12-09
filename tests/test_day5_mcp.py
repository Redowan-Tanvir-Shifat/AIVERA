"""Day 5 verification tests: Dynamic In-Process FastMCP Host, Autonomy & Brain Tool Loop."""

import asyncio
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from aivera.core.app import create_app
from aivera.core.config import Settings
from aivera.core.telemetry import TelemetryService
from aivera.mcp.host import MCPToolHost
from aivera.mcp.memory_tools import register_core_tools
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


def test_mcp_dynamic_selection_and_autonomy_gate(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "mcp.db")
    telemetry = TelemetryService(db)
    store = HybridSQLiteMemoryStore(db, DeterministicEmbedder())
    host = MCPToolHost(telemetry)
    register_core_tools(host, store)

    # Dynamic selection picks relevant tools and caps at max_tools
    selected = host.select_tools("Bhai ajke koyta baje? Ar amar note remember koro", max_tools=3)
    assert len(selected) == 3
    names = {t.name for t in selected}
    assert "get_current_time" in names

    # Level 0: get_current_time works on Windows even without tzdata
    res_time = asyncio.run(host.execute("get_current_time", {}, event_id="ev-time"))
    assert res_time.ok
    assert "Asia/Dhaka" in res_time.output

    # Level 1: remember_fact executes & writes audit log
    res_l1 = asyncio.run(
        host.execute(
            "remember_fact",
            {"content": "Client Rahim prefers WhatsApp calls after 4 PM.", "category": "contact"},
            event_id="ev-l1",
        )
    )
    assert res_l1.ok
    assert store.stats()["total_memories"] == 1
    assert telemetry.get_summary()["total_audits"] == 1

    # Level 2: forget_memory blocks without confirmed=True
    res_blocked = asyncio.run(
        host.execute("forget_memory", {"query": "Client Rahim"}, event_id="ev-l2-block", confirmed=False)
    )
    assert not res_blocked.ok
    assert res_blocked.requires_confirmation
    assert store.stats()["total_memories"] == 1

    # Level 2: executes cleanly when confirmed=True
    res_ok = asyncio.run(
        host.execute("forget_memory", {"query": "Client Rahim"}, event_id="ev-l2-ok", confirmed=True)
    )
    assert res_ok.ok
    assert store.stats()["total_memories"] == 0


def test_brain_executes_mcp_tool_call_and_replies_via_websocket(tmp_path: Path) -> None:
    cfg = Settings(aivera_data_dir=tmp_path, gemini_api_key="test-key", groq_api_key="")
    app = create_app(cfg, embedder=DeterministicEmbedder())

    call_count = 0

    async def fake_acompletion(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            assert "tools" in kwargs and len(kwargs["tools"]) <= 5
            return SimpleNamespace(
                model="gemini-flash-latest",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="",
                            tool_calls=[
                                SimpleNamespace(
                                    id="tc-1",
                                    function=SimpleNamespace(
                                        name="remember_fact",
                                        arguments='{"content": "User likes dark mode.", "category": "preference", "language": "en"}',
                                    ),
                                )
                            ],
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20),
            )
        return SimpleNamespace(
            model="gemini-flash-latest",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"reply": "Saved! I will remember you like dark mode.", "language": "en", "intent": "remember"}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=95, completion_tokens=16),
        )

    with patch("aivera.brain.orchestrator.litellm.acompletion", side_effect=fake_acompletion):
        with TestClient(app) as client:
            tools_res = client.get("/mcp/tools").json()
            assert len(tools_res["tools"]) >= 4

            with client.websocket_connect("/ws/console") as ws:
                ws.receive_json()
                ws.send_json({"text": "Remember that I like dark mode"})
                reply = ws.receive_json()
                assert reply["type"] == "reply"
                assert "remember_fact" in reply["tools_used"]
                assert "dark mode" in reply["text"]

            assert client.get("/memory/stats").json()["total_memories"] == 1

