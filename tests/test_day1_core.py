"""Day 1 verification tests for Headless FastAPI Core, Event Bus & WebSocket console."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from aivera.core.app import create_app
from aivera.core.autonomy import AutonomyLevel, requires_confirmation
from aivera.core.config import Settings
from aivera.core.events import Event, EventBus


def test_health_endpoint() -> None:
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["service"] == "aivera-core"


def test_event_bus_pubsub() -> None:
    async def run() -> list[Event]:
        bus = EventBus()
        received: list[Event] = []

        async def handler(ev: Event) -> None:
            received.append(ev)

        bus.subscribe("user.command", handler)
        count = await bus.publish(Event(topic="user.command", payload={"text": "Salam"}))
        assert count == 1
        return received

    events = asyncio.run(run())
    assert len(events) == 1
    assert events[0].payload["text"] == "Salam"


def test_autonomy_levels() -> None:
    assert not requires_confirmation(AutonomyLevel.LEVEL_0_READ_ONLY)
    assert not requires_confirmation(AutonomyLevel.LEVEL_1_LOCAL_AUDIT)
    assert requires_confirmation(AutonomyLevel.LEVEL_2_CONFIRM_REQUIRED)


def test_websocket_console_roundtrip(tmp_path: Path) -> None:
    cfg = Settings(aivera_data_dir=tmp_path, gemini_api_key="test-key", groq_api_key="")
    app = create_app(cfg)
    fake_resp = SimpleNamespace(
        model="gemini-2.5-flash",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"reply": "Status OK for: Hey Aivera, status check", "language": "en", "intent": "status"}'
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=8),
    )

    with patch("aivera.brain.orchestrator.litellm.acompletion", new=AsyncMock(return_value=fake_resp)):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/console") as ws:
                welcome = ws.receive_json()
                assert welcome["type"] == "welcome"

                ws.send_json({"text": "Hey Aivera, status check"})
                reply = ws.receive_json()
                assert reply["type"] == "reply"
                assert "Hey Aivera, status check" in reply["text"]

