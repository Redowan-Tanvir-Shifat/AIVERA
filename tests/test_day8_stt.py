"""Day 8 verification tests: Groq Whisper STT + faster-whisper local fallback."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from aivera.core.config import Settings
from aivera.edge.audio import pcm16_to_wav_bytes
from aivera.edge.stt import BanglishSpeechToText


def test_stt_empty_audio_returns_empty() -> None:
    stt = BanglishSpeechToText(Settings(groq_api_key="test-groq"))
    res = asyncio.run(stt.transcribe(b""))
    assert res.text == ""
    assert res.provider == "none"


def test_stt_uses_groq_whisper_with_banglish_prompt() -> None:
    stt = BanglishSpeechToText(Settings(groq_api_key="test-groq"))
    wav = pcm16_to_wav_bytes(b"\x00\x00" * 1600)

    mock_resp = SimpleNamespace(
        status_code=200,
        raise_for_status=lambda: None,
        json=lambda: {"text": "Ajke koyta baje?"},
    )

    with patch("aivera.edge.stt.httpx.AsyncClient.post", new=AsyncMock(return_value=mock_resp)) as post_mock:
        res = asyncio.run(stt.transcribe(wav))

    assert res.text == "Ajke koyta baje?"
    assert res.provider == "groq-whisper"
    assert post_mock.called


def test_stt_fails_over_to_local_faster_whisper_on_429(tmp_path: Path) -> None:
    stt = BanglishSpeechToText(Settings(aivera_data_dir=tmp_path, groq_api_key="test-groq"))
    wav = pcm16_to_wav_bytes(b"\x00\x00" * 1600)

    with (
        patch(
            "aivera.edge.stt.httpx.AsyncClient.post",
            new=AsyncMock(side_effect=httpx.ConnectError("429 or offline")),
        ),
        patch.object(stt, "_transcribe_local", return_value="Offline local transcription"),
    ):
        res = asyncio.run(stt.transcribe(wav))

    assert res.text == "Offline local transcription"
    assert res.provider == "faster-whisper-local"

