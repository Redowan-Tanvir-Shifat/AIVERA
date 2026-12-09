"""Day 3 verification tests: Working Memory, Brain Orchestrator & Failover."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from aivera.brain.orchestrator import BrainOrchestrator
from aivera.core.app import create_app
from aivera.core.config import Settings
from aivera.core.telemetry import TelemetryService
from aivera.memory.database import LocalDatabase
from aivera.memory.working import WorkingMemory


def test_parse_structured_strips_prose_before_fenced_json(tmp_path: Path) -> None:
    cfg = Settings(aivera_data_dir=tmp_path)
    db = LocalDatabase(cfg.db_path)
    brain = BrainOrchestrator(cfg, WorkingMemory(5), TelemetryService(db))
    messy = (
        'Hey! Ready to help. ```json {"reply": "Hey! Ready to help.", '
        '"language": "en", "intent": "greeting", "correction_meaning": "", "new_banglish": []} ```'
    )
    parsed = brain._parse_structured(messy)
    assert parsed.reply == "Hey! Ready to help."
    assert "```json" not in parsed.reply
    assert '"intent"' not in parsed.reply


def _fake_litellm_response(content: str, model: str, p_tok: int = 40, c_tok: int = 18):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=p_tok, completion_tokens=c_tok),
    )


def test_working_memory_rolling_15_turn_cap() -> None:
    wm = WorkingMemory(max_turns=2)
    for i in range(5):
        wm.add_message("s1", "user", f"msg-{i}")
        wm.add_message("s1", "assistant", f"rep-{i}")
    history = wm.get_history("s1")
    assert len(history) == 4
    assert history[0]["content"] == "msg-3"
    assert history[-1]["content"] == "rep-4"


def test_brain_failover_from_gemini_429_to_groq(tmp_path: Path) -> None:
    cfg = Settings(
        aivera_data_dir=tmp_path,
        gemini_api_key="test-gemini",
        groq_api_key="test-groq",
        aivera_primary_model="gemini/gemini-flash-latest",
        aivera_secondary_model="gemini/gemma-4-31b-it",
        aivera_fallback_model="groq/qwen/qwen3.8-27b",
    )
    db = LocalDatabase(cfg.db_path)
    telemetry = TelemetryService(db)
    wm = WorkingMemory(max_turns=15)
    brain = BrainOrchestrator(cfg, wm, telemetry)

    called_models: list[str] = []

    async def mock_acompletion(**kwargs):
        model = kwargs["model"]
        called_models.append(model)
        if model.startswith("gemini/"):
            raise RuntimeError("HTTP 429 Too Many Requests")
        return _fake_litellm_response(
            '{"reply": "Ji bhai, ami ready achi!", "language": "banglish", "intent": "greeting"}',
            model="qwen/qwen3.8-27b",
        )

    with patch("aivera.brain.orchestrator.litellm.acompletion", side_effect=mock_acompletion):
        res = asyncio.run(brain.think("sess-1", "Bhai ki obostha?", "ev-429"))

    assert called_models == [
        "gemini/gemini-flash-latest",
        "gemini/gemma-4-31b-it",
        "groq/qwen/qwen3.8-27b",
    ]
    assert res.reply == "Ji bhai, ami ready achi!"
    assert res.language == "banglish"
    assert res.model_used == "qwen/qwen3.8-27b"
    assert telemetry.get_summary()["total_calls"] == 1


def test_websocket_console_uses_brain_and_logs_tokens(tmp_path: Path) -> None:
    cfg = Settings(
        aivera_data_dir=tmp_path,
        gemini_api_key="test-gemini",
        groq_api_key="test-groq",
    )
    app = create_app(cfg)

    fake_resp = _fake_litellm_response(
        '{"reply": "Hey! AIVERA kernel is ready.", "language": "en", "intent": "status"}',
        model="gemini-2.5-flash",
        p_tok=55,
        c_tok=12,
    )

    with patch(
        "aivera.brain.orchestrator.litellm.acompletion",
        new=AsyncMock(return_value=fake_resp),
    ):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/console") as ws:
                ws.receive_json()  # welcome
                ws.send_json({"text": "Hey Aivera, status check"})
                reply = ws.receive_json()
                assert reply["type"] == "reply"
                assert reply["text"] == "Hey! AIVERA kernel is ready."
                assert reply["tokens"]["prompt"] == 55
                assert reply["tokens"]["completion"] == 12

            summary = client.get("/telemetry/summary").json()
            assert summary["total_calls"] == 1
            assert summary["total_prompt_tokens"] == 55
            assert summary["total_completion_tokens"] == 12

