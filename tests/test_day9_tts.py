"""Day 9 verification tests: Bilingual TTS, AudioFeedbackLock, and pycaw Loud Mode."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from aivera.edge.audio import AudioFeedbackLock
from aivera.edge.tts import BilingualSpeechEngine, WindowsVolumeController, apply_commander_dsp


def test_tts_selects_correct_voice_and_locks_mic() -> None:
    lock = AudioFeedbackLock(cooldown_ms=100)
    tts = BilingualSpeechEngine(feedback_lock=lock, voice_style="commander")

    assert tts.select_voice("bn") == "bn-BD-PradeepNeural"
    assert tts.select_voice("en") == "en-US-DavisNeural"
    assert tts.select_voice("banglish") == "en-US-DavisNeural"

    with patch.object(tts, "_play_with_fallback", new=AsyncMock(return_value="edge-tts:en-US-DavisNeural")):
        provider = asyncio.run(tts.speak("Hello Tanvir!", language="en"))

    assert provider == "edge-tts:en-US-DavisNeural"
    assert lock.is_muted()  # Still inside 100ms tail cooldown immediately after speak()


def test_commander_dsp_preserves_shape_without_clipping() -> None:
    tone = (0.8 * np.sin(np.linspace(0, 20 * np.pi, 4800))).astype(np.float32)
    processed = apply_commander_dsp(tone, sample_rate=24_000)
    assert processed.shape == tone.shape
    assert processed.dtype == np.float32
    assert float(np.max(np.abs(processed))) <= 0.985


def test_tts_falls_back_to_offline_sapi_when_edge_fails() -> None:
    tts = BilingualSpeechEngine(feedback_lock=AudioFeedbackLock(cooldown_ms=10))
    with (
        patch.object(tts, "_synthesize_edge_tts", new=AsyncMock(side_effect=RuntimeError("offline"))),
        patch.object(tts, "_speak_offline_sapi") as sapi_mock,
    ):
        provider = asyncio.run(tts.speak("Offline alert!", language="en"))

    assert provider == "pyttsx3-offline"
    sapi_mock.assert_called_once_with("Offline alert!")


def test_pycaw_loud_mode_boosts_and_restores_volume() -> None:
    fake_endpoint = MagicMock()
    fake_endpoint.GetMasterVolumeLevelScalar.return_value = 0.35
    fake_endpoint.GetMute.return_value = 1  # Previously muted

    vol = WindowsVolumeController()
    with patch.object(vol, "_get_endpoint", return_value=fake_endpoint):
        with vol.loud_mode(0.90):
            fake_endpoint.SetMute.assert_any_call(0, None)
            fake_endpoint.SetMasterVolumeLevelScalar.assert_any_call(0.90, None)

    # Restored original volume (0.35) and mute state (1)
    fake_endpoint.SetMasterVolumeLevelScalar.assert_called_with(0.35, None)
    fake_endpoint.SetMute.assert_called_with(1, None)

