"""Day 2 verification tests: SQLite WAL, Telemetry, and Secret-Targeted Sanitizer."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient

from aivera.core.app import create_app
from aivera.core.autonomy import AutonomyLevel
from aivera.core.config import Settings
from aivera.core.sanitizer import SecretSanitizer
from aivera.core.telemetry import TelemetryRecord, TelemetryService
from aivera.memory.database import LocalDatabase


def test_sqlite_wal_mode(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "test.db")
    with db.connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"


def test_telemetry_and_audit_logging(tmp_path: Path) -> None:
    db = LocalDatabase(tmp_path / "telemetry.db")
    telemetry = TelemetryService(db)

    telemetry.log_inference(
        TelemetryRecord(
            event_id="ev-1",
            pipeline="command",
            model="gemma-4-31b",
            latency_ms=142.5,
            prompt_tokens=120,
            completion_tokens=45,
            estimated_cost_usd=0.0,
        )
    )
    telemetry.log_audit(
        event_id="ev-1",
        action_name="log_expense",
        level=AutonomyLevel.LEVEL_1_LOCAL_AUDIT,
        confirmed=True,
        summary="Logged 450 BDT lunch",
    )

    summary = telemetry.get_summary()
    assert summary["total_calls"] == 1
    assert summary["avg_latency_ms"] == 142.5
    assert summary["total_prompt_tokens"] == 120
    assert summary["total_completion_tokens"] == 45
    assert summary["total_audits"] == 1


def test_secret_sanitizer_masks_secrets_without_corrupting_banglish_math() -> None:
    sanitizer = SecretSanitizer()
    raw = (
        "Bhai Amar OTP is 482910, key AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz12345, "
        "ar Rahim ke lunch e 450 taka disi 5 PM e."
    )
    result = sanitizer.sanitize(raw)

    assert "482910" not in result.text
    assert "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz12345" not in result.text
    assert result.redacted_count == 2

    # Invariant 5: Ordinary numbers and names must remain intact for tool schemas
    assert "450 taka" in result.text
    assert "Rahim" in result.text
    assert "5 PM" in result.text

    # Reversible re-hydration works locally
    assert sanitizer.rehydrate(result.text, result) == raw


def test_telemetry_endpoint_and_ws_sanitization(tmp_path: Path) -> None:
    cfg = Settings(aivera_data_dir=tmp_path, gemini_api_key="test-key", groq_api_key="")
    app = create_app(cfg)
    captured_prompts: list[str] = []

    async def fake_acompletion(**kwargs):
        user_msg = kwargs["messages"][-1]["content"]
        captured_prompts.append(user_msg)
        return SimpleNamespace(
            model="gemini-2.5-flash",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=f'{{"reply": "Logged: {user_msg}", "language": "en", "intent": "log"}}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
        )

    with patch("aivera.brain.orchestrator.litellm.acompletion", side_effect=fake_acompletion):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/console") as ws:
                ws.receive_json()  # welcome
                ws.send_json({"text": "My OTP is 994411 and lunch was 300 taka"})
                reply = ws.receive_json()
                assert reply["type"] == "reply"
                assert "994411" not in captured_prompts[0]
                assert "300 taka" in captured_prompts[0]
                assert reply["redacted_count"] == 1

            summary = client.get("/telemetry/summary").json()
            assert summary["total_calls"] == 1

