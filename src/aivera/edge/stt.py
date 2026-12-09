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


ENGLISH_STT_PROMPT = "A.I.V.E.R.A., Redowan Tanvir Shifat, AIVERA please wake up, English voice command."


def _is_english_transcript(text: str, detected_lang: str) -> bool:
    """Return True only when Whisper detected English and text uses Latin characters."""
    lang = detected_lang.strip().lower()
    if lang and lang not in ("en", "english"):
        return False
    # Reject non-Latin scripts (Bengali, Devanagari, Arabic, CJK, etc.)
    return not any(ord(ch) > 127 and ch.isalpha() for ch in text)


@dataclass(frozen=True)
class TranscriptionResult:
    """Output from speech-to-text transcription."""

    text: str
    provider: str
    latency_ms: float
    language: str = "en"
    is_english: bool = True


class BanglishSpeechToText:
    """Transcribes 16 kHz WAV audio via Groq Whisper with local CPU faster-whisper fallback."""

    def __init__(
        self,
        settings: Settings,
        local_model_size: str = "base",
        groq_model: str = "whisper-large-v3-turbo",
        english_only: bool = True,
    ) -> None:
        self.settings = settings
        self.local_model_size = local_model_size
        self.groq_model = groq_model
        self.english_only = english_only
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
                text, lang = await self._transcribe_groq(wav_bytes)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                clean = text.strip()
                is_en = _is_english_transcript(clean, lang) if self.english_only else True
                return TranscriptionResult(
                    text=clean,
                    provider="groq-whisper",
                    latency_ms=latency_ms,
                    language=lang or "en",
                    is_english=is_en,
                )
            except Exception:
                pass  # Fail over seamlessly to local CPU faster-whisper

        res = self._transcribe_local(wav_bytes)
        if isinstance(res, tuple):
            text, lang = res
        else:
            text, lang = str(res), "en"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        clean = text.strip()
        is_en = _is_english_transcript(clean, lang) if self.english_only else True
        return TranscriptionResult(
            text=clean,
            provider="faster-whisper-local",
            latency_ms=latency_ms,
            language=lang or "en",
            is_english=is_en,
        )

    def transcribe_local_only(
        self,
        wav_bytes: bytes,
        prompt: str = ENGLISH_STT_PROMPT,
        force_english: bool = True,
    ) -> TranscriptionResult:
        """Offline 0-quota CPU transcription for standby wake-phrase verification."""
        if not wav_bytes:
            return TranscriptionResult(text="", provider="none", latency_ms=0.0)
        t0 = time.perf_counter()
        res = self._transcribe_local(wav_bytes, prompt=prompt, force_english=force_english)
        if isinstance(res, tuple):
            text, lang = res
        else:
            text, lang = str(res), "en"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        clean = text.strip()
        is_en = _is_english_transcript(clean, lang) if self.english_only else True
        return TranscriptionResult(
            text=clean,
            provider="faster-whisper-local",
            latency_ms=latency_ms,
            language=lang or "en",
            is_english=is_en,
        )

    async def _transcribe_groq(self, wav_bytes: bytes) -> tuple[str, str]:
        headers = {"Authorization": f"Bearer {self.settings.groq_api_key}"}
        files = {"file": ("command.wav", wav_bytes, "audio/wav")}
        data = {
            "model": self.groq_model,
            "prompt": ENGLISH_STT_PROMPT if self.english_only else BANGLISH_STT_PROMPT,
            "response_format": "verbose_json",
            "temperature": "0.0",
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(GROQ_STT_URL, headers=headers, files=files, data=data)
            resp.raise_for_status()
            payload = resp.json()
        return str(payload.get("text", "")), str(payload.get("language", "en"))

    def _transcribe_local(
        self,
        wav_bytes: bytes,
        prompt: str = ENGLISH_STT_PROMPT,
        force_english: bool = False,
    ) -> tuple[str, str]:
        model = self._get_local_model()
        kwargs: dict[str, object] = {"beam_size": 1, "initial_prompt": prompt}
        if force_english:
            kwargs["language"] = "en"
        segments, info = model.transcribe(io.BytesIO(wav_bytes), **kwargs)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        lang = str(getattr(info, "language", "en") or "en")
        return text, lang

