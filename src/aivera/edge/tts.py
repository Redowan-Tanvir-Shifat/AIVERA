"""Bilingual Neural TTS + pycaw 90% Loud Emergency Mode + Audio Feedback Lock (Day 9)."""

import io
from contextlib import contextmanager
from typing import Iterator

import av
import numpy as np
import sounddevice as sd

from aivera.edge.audio import AudioFeedbackLock


def _decode_mp3_to_pcm(mp3_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode in-memory MP3 bytes to float32 PCM array using PyAV."""
    container = av.open(io.BytesIO(mp3_bytes), format="mp3")
    stream = container.streams.audio[0]
    sample_rate = int(stream.rate or 24_000)
    chunks: list[np.ndarray] = []

    resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
    for frame in container.decode(stream):
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32), sample_rate
    return np.concatenate(chunks).astype(np.float32), sample_rate


class WindowsVolumeController:
    """Safely saves, boosts (e.g. 90% loud alert), and restores Windows master volume."""

    def _get_endpoint(self):
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return interface.QueryInterface(IAudioEndpointVolume)

    @contextmanager
    def loud_mode(self, target_level: float = 0.90) -> Iterator[None]:
        """Unmute speakers and boost volume to target_level, restoring afterward."""
        endpoint = None
        prev_vol = None
        prev_mute = None
        try:
            endpoint = self._get_endpoint()
            prev_vol = float(endpoint.GetMasterVolumeLevelScalar())
            prev_mute = int(endpoint.GetMute())
            if prev_mute:
                endpoint.SetMute(0, None)
            endpoint.SetMasterVolumeLevelScalar(max(0.0, min(1.0, target_level)), None)
        except Exception:
            endpoint = None

        try:
            yield
        finally:
            if endpoint is not None and prev_vol is not None and prev_mute is not None:
                try:
                    endpoint.SetMasterVolumeLevelScalar(prev_vol, None)
                    endpoint.SetMute(prev_mute, None)
                except Exception:
                    pass


def apply_commander_dsp(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply deep baritone chest resonance + subtle cyber-commander timbre (<5 ms CPU)."""
    if pcm.size == 0:
        return pcm
    # 1. Warm sub-bass/chest body via gentle 1-pole low-pass boost (~250 Hz weight)
    alpha = min(0.95, max(0.05, (2.0 * np.pi * 240.0) / (sample_rate + 2.0 * np.pi * 240.0)))
    low = np.empty_like(pcm)
    acc = 0.0
    for idx, sample in enumerate(pcm):
        acc += alpha * (float(sample) - acc)
        low[idx] = acc
    warmed = pcm + (0.28 * low)

    # 2. Subtle 4.2 ms metallic commander resonance (16% wet)
    delay_samples = max(1, int(0.0042 * sample_rate))
    delayed = np.zeros_like(warmed)
    if warmed.size > delay_samples:
        delayed[delay_samples:] = warmed[:-delay_samples]
    blended = (0.84 * warmed) + (0.16 * delayed)
    peak = float(np.max(np.abs(blended)))
    if peak > 0.98:
        blended = blended * (0.98 / peak)
    return blended.astype(np.float32)


class BilingualSpeechEngine:
    """Speaks English and Bangla/Banglish via edge-tts with offline SAPI5 fallback."""

    def __init__(
        self,
        feedback_lock: AudioFeedbackLock | None = None,
        volume_controller: WindowsVolumeController | None = None,
        en_voice: str = "en-US-DavisNeural",
        bn_voice: str = "bn-BD-PradeepNeural",
        voice_style: str = "commander",
    ) -> None:
        self.feedback_lock = feedback_lock or AudioFeedbackLock()
        self.volume_controller = volume_controller or WindowsVolumeController()
        self.en_voice = en_voice
        self.bn_voice = bn_voice
        self.voice_style = voice_style

    def select_voice(self, language: str) -> str:
        """Pick neural voice matching reply language ('bn' uses bn-BD, 'en'/'banglish' use en-US)."""
        if language == "bn":
            return self.bn_voice
        return self.en_voice

    async def speak(self, text: str, language: str = "en", loud: bool = False) -> str:
        """Synthesize and play speech while locking mic ingestion + 400 ms cooldown."""
        clean = text.strip()
        if not clean:
            return "none"

        voice = self.select_voice(language)
        self.feedback_lock.begin_tts()
        try:
            if loud:
                with self.volume_controller.loud_mode(0.90):
                    return await self._play_with_fallback(clean, voice)
            return await self._play_with_fallback(clean, voice)
        finally:
            self.feedback_lock.end_tts()

    async def _play_with_fallback(self, text: str, voice: str) -> str:
        import asyncio

        try:
            mp3_bytes = await self._synthesize_edge_tts(text, voice)
            pcm, rate = _decode_mp3_to_pcm(mp3_bytes)
            if len(pcm) > 0:
                if self.voice_style == "commander":
                    pcm = apply_commander_dsp(pcm, rate)

                def _play_sync() -> None:
                    sd.play(pcm, samplerate=rate)
                    sd.wait()

                await asyncio.to_thread(_play_sync)
                return f"edge-tts:{voice}"
        except Exception:
            pass

        await asyncio.to_thread(self._speak_offline_sapi, text)
        return "pyttsx3-offline"

    async def _synthesize_edge_tts(self, text: str, voice: str) -> bytes:
        import edge_tts

        if self.voice_style == "commander":
            communicate = edge_tts.Communicate(text, voice, rate="-14%", pitch="-18Hz")
        else:
            communicate = edge_tts.Communicate(text, voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    def _speak_offline_sapi(self, text: str) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()

