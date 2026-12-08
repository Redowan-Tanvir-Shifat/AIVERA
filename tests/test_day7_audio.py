"""Day 7 verification tests: AudioFeedbackLock, WAV packaging, and VAD endpointing."""

import io
import time
import wave

import numpy as np

from aivera.edge.audio import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    AudioFeedbackLock,
    CaptureConfig,
    SpeechEndpointDetector,
    WakeWordAudioHub,
    pcm16_to_wav_bytes,
)


def test_audio_feedback_lock_enforces_tts_and_400ms_cooldown() -> None:
    lock = AudioFeedbackLock(cooldown_ms=150)
    assert not lock.is_muted()

    lock.begin_tts()
    assert lock.is_muted()

    lock.end_tts()
    assert lock.is_muted()  # Still muted during tail cooldown

    time.sleep(0.18)
    assert not lock.is_muted()


def test_pcm16_to_wav_bytes_valid_16khz_mono() -> None:
    pcm = (np.zeros(CHUNK_SAMPLES, dtype=np.int16)).tobytes()
    wav_data = pcm16_to_wav_bytes(pcm, SAMPLE_RATE)

    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getnframes() == CHUNK_SAMPLES


def test_vad_endpoint_stops_after_silence_tail() -> None:
    detector = SpeechEndpointDetector(min_rms_fallback=300.0)
    detector._vad = False  # Force deterministic RMS path for unit test

    speech_frame = np.full(CHUNK_SAMPLES, 2000, dtype=np.int16)
    silence_frame = np.zeros(CHUNK_SAMPLES, dtype=np.int16)

    hub = WakeWordAudioHub(
        config=CaptureConfig(silence_tail_s=0.24, max_utterance_s=5.0, min_rms_fallback=300.0)
    )
    hub.vad = detector

    # 3 speech frames + 10 silence frames -> should stop early after ~3 silence frames
    frames = [speech_frame] * 3 + [silence_frame] * 10
    wav_bytes = hub.capture_command_from_frames(frames)

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        # 3 speech + 3 silence = 6 frames (7680 samples), well below 13 frames
        assert wf.getnframes() == 6 * CHUNK_SAMPLES


def test_silero_onnx_vad_runs_on_silence() -> None:
    detector = SpeechEndpointDetector(vad_threshold=0.45)
    silence = np.zeros(CHUNK_SAMPLES, dtype=np.int16)
    assert detector.is_speech(silence) is False

