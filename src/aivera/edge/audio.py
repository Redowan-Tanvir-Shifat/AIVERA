"""Core Audio Input Hub: Wake Word, VAD Endpointing & Audio Feedback Lock (Day 7)."""

import io
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable

import numpy as np

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz (openWakeWord frame size)


def pcm16_to_wav_bytes(pcm_int16: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into an in-memory WAV container for STT."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16)
    return buf.getvalue()


class AudioFeedbackLock:
    """Mutes mic ingestion during TTS playback + 400 ms cooldown (Invariant 3)."""

    def __init__(self, cooldown_ms: int = 400) -> None:
        self.cooldown_s = cooldown_ms / 1000.0
        self._lock = threading.Lock()
        self._tts_active = False
        self._cooldown_until = 0.0

    def begin_tts(self) -> None:
        """Call right before speaking TTS."""
        with self._lock:
            self._tts_active = True

    def end_tts(self) -> None:
        """Call right after TTS finishes; starts the 400 ms tail cooldown."""
        with self._lock:
            self._tts_active = False
            self._cooldown_until = time.monotonic() + self.cooldown_s

    def is_muted(self) -> bool:
        """Return True if microphone frames must be discarded."""
        with self._lock:
            if self._tts_active:
                return True
            return time.monotonic() < self._cooldown_until


@dataclass
class CaptureConfig:
    """Tuning parameters for wake-word & VAD speech endpointing."""

    wake_model: str = "hey_jarvis"
    wake_threshold: float = 0.25
    vad_threshold: float = 0.45
    silence_tail_s: float = 1.2
    max_utterance_s: float = 15.0
    min_rms_fallback: float = 350.0


class SpeechEndpointDetector:
    """Detects speech vs background fan noise using Silero VAD ONNX (with RMS fallback)."""

    def __init__(self, vad_threshold: float = 0.45, min_rms_fallback: float = 350.0) -> None:
        self.vad_threshold = vad_threshold
        self.min_rms_fallback = min_rms_fallback
        self._vad = None

    def _get_vad(self):
        if self._vad is None:
            try:
                from openwakeword.vad import VAD

                self._vad = VAD()
            except Exception:
                self._vad = False
        return self._vad

    def is_speech(self, frame_int16: np.ndarray) -> bool:
        """Return True when an 80 ms 16 kHz int16 frame contains human speech."""
        vad = self._get_vad()
        if vad:
            raw = vad.predict(frame_int16)
            score = float(raw) if raw is not None else 0.0
            return score >= self.vad_threshold

        # Lightweight RMS energy fallback when ONNX VAD is unavailable
        rms = float(np.sqrt(np.mean(frame_int16.astype(np.float32) ** 2)))
        return rms >= self.min_rms_fallback


class WakeWordAudioHub:
    """Streams 16 kHz mono mic audio into openWakeWord + VAD and captures commands."""

    def __init__(
        self,
        feedback_lock: AudioFeedbackLock | None = None,
        config: CaptureConfig | None = None,
    ) -> None:
        self.feedback_lock = feedback_lock or AudioFeedbackLock()
        self.config = config or CaptureConfig()
        self.vad = SpeechEndpointDetector(
            vad_threshold=self.config.vad_threshold,
            min_rms_fallback=self.config.min_rms_fallback,
        )
        self._oww = None

    def _get_oww(self):
        if self._oww is None:
            import openwakeword
            from openwakeword.model import Model

            openwakeword.utils.download_models([self.config.wake_model])
            self._oww = Model(
                wakeword_models=[self.config.wake_model],
                inference_framework="onnx",
            )
        return self._oww

    def check_wake_word(self, frame_int16: np.ndarray) -> tuple[bool, float]:
        """Score a single 80 ms int16 frame against the wake-word model."""
        if self.feedback_lock.is_muted():
            return False, 0.0
        oww = self._get_oww()
        preds = oww.predict(frame_int16)
        best_score = max((float(v) for v in preds.values()), default=0.0)
        return best_score >= self.config.wake_threshold, best_score

    def capture_command_from_frames(self, frames: list[np.ndarray]) -> bytes:
        """Record frames until silence_tail_s of non-speech or max_utterance_s."""
        max_frames = int((self.config.max_utterance_s * SAMPLE_RATE) / CHUNK_SAMPLES)
        silence_limit = max(1, int((self.config.silence_tail_s * SAMPLE_RATE) / CHUNK_SAMPLES))

        captured: list[np.ndarray] = []
        heard_speech = False
        silent_frames = 0

        for frame in frames[:max_frames]:
            if self.feedback_lock.is_muted():
                continue
            captured.append(frame)
            if self.vad.is_speech(frame):
                heard_speech = True
                silent_frames = 0
            elif heard_speech:
                silent_frames += 1
                if silent_frames >= silence_limit:
                    break

        if not captured:
            return b""
        pcm = np.concatenate(captured).astype(np.int16).tobytes()
        return pcm16_to_wav_bytes(pcm, SAMPLE_RATE)

    def listen_once(self, on_wake: Callable[[], None] | None = None) -> bytes:
        """Listen on default Windows microphone for wake phrase, then capture command WAV."""
        import sounddevice as sd

        max_frames = int((self.config.max_utterance_s * SAMPLE_RATE) / CHUNK_SAMPLES)
        silence_limit = max(1, int((self.config.silence_tail_s * SAMPLE_RATE) / CHUNK_SAMPLES))

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_SAMPLES,
        ) as stream:
            oww = self._get_oww()
            if hasattr(oww, "reset"):
                oww.reset()

            # 1. Wait for wake word
            while True:
                data, _ = stream.read(CHUNK_SAMPLES)
                frame = data[:, 0]
                triggered, _ = self.check_wake_word(frame)
                if triggered:
                    if on_wake:
                        on_wake()
                    break

            # 2. Capture spoken command until VAD silence tail
            captured: list[np.ndarray] = []
            heard_speech = False
            silent_frames = 0
            for _ in range(max_frames):
                data, _ = stream.read(CHUNK_SAMPLES)
                frame = data[:, 0]
                if self.feedback_lock.is_muted():
                    continue
                captured.append(frame.copy())
                if self.vad.is_speech(frame):
                    heard_speech = True
                    silent_frames = 0
                elif heard_speech:
                    silent_frames += 1
                    if silent_frames >= silence_limit:
                        break

        if not captured:
            return b""
        pcm = np.concatenate(captured).astype(np.int16).tobytes()
        return pcm16_to_wav_bytes(pcm, SAMPLE_RATE)

