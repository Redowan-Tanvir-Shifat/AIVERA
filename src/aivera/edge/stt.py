"""Banglish-Conditioned Speech-to-Text: Groq Whisper Primary + Local faster-whisper Fallback (Day 8)."""

import io
import time
from dataclasses import dataclass

import httpx

from aivera.core.config import Settings

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
BANGLISH_STT_PROMPT = (
    "Aivera, Dhaka, Banglish, taka, bKash, Nagad, invoice, bhai, "
    "ajke, kal, koyta baje, mone rakho, FastAPI, VS Code."
)


@dataclass(frozen=True)
class TranscriptionResult:
    """Output from speech-to-text transcription."""

    text: str
    provider: str
    latency_ms: float


class BanglishSpeechToText:
    """Transcribes 16 kHz WAV audio via Groq Whisper with local CPU faster-whisper fallback."""

    def __init__(
        self,
        settings: Settings,
        local_model_size: str = "base",
        groq_model: str = "whisper-large-v3-turbo",
    ) -> None:
        self.settings = settings
        self.local_model_size = local_model_size
        self.groq_model = groq_model
        self._local_model = None

    def _get_local_model(self):
        if self._local_model is None:
            from faster_whisper import WhisperModel

            self._local_model = WhisperModel(
                self.local_model_size,
                device="cpu",
                compute_type="int8",
            )
        return self._local_model

    async def transcribe(self, wav_bytes: bytes) -> TranscriptionResult:
        """Transcribe WAV bytes via Groq Whisper, falling back to local faster-whisper."""
        if not wav_bytes:
            return TranscriptionResult(text="", provider="none", latency_ms=0.0)

        t0 = time.perf_counter()

        if self.settings.groq_api_key:
            try:
                text = await self._transcribe_groq(wav_bytes)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return TranscriptionResult(
                    text=text.strip(),
                    provider="groq-whisper",
                    latency_ms=latency_ms,
                )
            except Exception:
                pass  # Fail over seamlessly to local CPU faster-whisper

        text = self._transcribe_local(wav_bytes)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TranscriptionResult(
            text=text.strip(),
            provider="faster-whisper-local",
            latency_ms=latency_ms,
        )

    async def _transcribe_groq(self, wav_bytes: bytes) -> str:
        headers = {"Authorization": f"Bearer {self.settings.groq_api_key}"}
        files = {"file": ("command.wav", wav_bytes, "audio/wav")}
        data = {
            "model": self.groq_model,
            "prompt": BANGLISH_STT_PROMPT,
            "response_format": "json",
            "temperature": "0.0",
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(GROQ_STT_URL, headers=headers, files=files, data=data)
            resp.raise_for_status()
            payload = resp.json()
        return str(payload.get("text", ""))

    def _transcribe_local(self, wav_bytes: bytes) -> str:
        model = self._get_local_model()
        segments, _ = model.transcribe(
            io.BytesIO(wav_bytes),
            beam_size=1,
            initial_prompt=BANGLISH_STT_PROMPT,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip())

