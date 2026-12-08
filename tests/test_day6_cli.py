"""Day 6 verification tests: Bilingual Text Console helpers & formatting."""

from io import StringIO
from rich.console import Console

from aivera.cli import format_reply_panel, is_server_running


def test_format_reply_panel_renders_banglish_and_confirmation() -> None:
    panel = format_reply_panel(
        {
            "text": "Confirm korle ami memory ta delete kore dibo.",
            "language": "banglish",
            "model": "qwen/qwen3.8-27b",
            "latency_ms": 210.5,
            "tools_used": ["forget_memory"],
            "confirmation_required": True,
        }
    )
    buf = StringIO()
    Console(file=buf, force_terminal=False).print(panel)
    rendered = buf.getvalue()
    assert "BANGLISH" in rendered
    assert "forget_memory" in rendered
    assert "/confirm" in rendered


def test_is_server_running_returns_false_on_unused_port() -> None:
    assert not is_server_running("http://127.0.0.1:59999")

