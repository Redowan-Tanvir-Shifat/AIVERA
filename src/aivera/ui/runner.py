"""HUD + Wake-Up + Voice/Face/Dark-Room Security + Brain/TTS Runner (Step 3B)."""

import asyncio
import difflib
import re
import sys
import threading
import time
from uuid import uuid4

import numpy as np
import sounddevice as sd
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from aivera.brain.learning import BanglishLearningEngine
from aivera.brain.orchestrator import BrainOrchestrator
from aivera.core.config import Settings, get_settings
from aivera.core.sanitizer import SecretSanitizer
from aivera.core.telemetry import TelemetryService
from aivera.edge.audio import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    AudioFeedbackLock,
    CaptureConfig,
    SpeechEndpointDetector,
    WakeWordAudioHub,
    pcm16_to_wav_bytes,
)
from aivera.edge.biometrics import SecurityGate
from aivera.edge.camera import SingletonCameraBus
from aivera.edge.stt import BanglishSpeechToText
from aivera.edge.tts import BilingualSpeechEngine
from aivera.mcp.host import MCPToolHost
from aivera.mcp.memory_tools import register_core_tools
from aivera.memory.database import LocalDatabase
from aivera.memory.embeddings import MultilingualEmbedder
from aivera.memory.store import HybridSQLiteMemoryStore
from aivera.memory.working import WorkingMemory
from aivera.ui.hud import AiveraHUD

BUILTIN_WAKE_MODELS = frozenset({"hey_jarvis", "alexa", "hey_mycroft", "hey_rhasspy"})


def matches_wake_phrase(transcript: str, target_phrase: str) -> bool:
    """Match the exact enrolled wake phrase (with Whisper phonetic normalization for 'AIVERA')."""
    clean_t = " ".join(re.findall(r"[a-z0-9]+", transcript.lower()))
    clean_target = " ".join(re.findall(r"[a-z0-9]+", target_phrase.lower()))
    if not clean_t or not clean_target:
        return False

    # Normalize common Whisper phonetic spellings of 'aivera'
    norm_t = clean_t
    for variant in ("a vera", "avera", "avira", "ivera", "rivera", "viara", "vera"):
        norm_t = re.sub(rf"\b{re.escape(variant)}\b", "aivera", norm_t)

    if clean_target in norm_t:
        return True

    ratio = difflib.SequenceMatcher(None, norm_t, clean_target).ratio()
    return ratio >= 0.88


def _make_tray_icon() -> QIcon:
    pix = QPixmap(32, 32)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor("#00E5FF"))
    p.setPen(QColor("#0A101C"))
    p.drawEllipse(4, 4, 24, 24)
    p.end()
    return QIcon(pix)


class AiveraHudController:
    """Coordinates idle wake listening, biometric gate, Brain, TTS, and Floating HUD."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.cfg = settings or get_settings()
        self.db = LocalDatabase(self.cfg.db_path)
        self.telemetry = TelemetryService(self.db)
        self.sanitizer = SecretSanitizer()
        self.store = HybridSQLiteMemoryStore(self.db, MultilingualEmbedder())
        self.learning = BanglishLearningEngine(
            self.db, self.cfg.models_dir, self.cfg.banglish_dataset_path
        )
        self.mcp_host = MCPToolHost(self.telemetry)
        register_core_tools(self.mcp_host, self.store, learning_engine=self.learning)
        self.brain = BrainOrchestrator(
            self.cfg,
            WorkingMemory(self.cfg.aivera_working_memory_turns),
            self.telemetry,
            memory_store=self.store,
            mcp_host=self.mcp_host,
            learning_engine=self.learning,
        )

        self.feedback_lock = AudioFeedbackLock(cooldown_ms=400)
        self.stt = BanglishSpeechToText(self.cfg)
        self.standby_stt = BanglishSpeechToText(self.cfg, local_model_size="tiny")
        self.tts = BilingualSpeechEngine(
            feedback_lock=self.feedback_lock,
            en_voice="en-US-ChristopherNeural",
            voice_style="commander",
        )
        self.cam = SingletonCameraBus(camera_index=0)
        self.gate = SecurityGate(self.cfg.models_dir / "biometric_profile.json")

        wake_word = self.gate.profile.wake_word if self.gate.profile else "hey_jarvis"
        self.wake_word = wake_word
        self.use_builtin_oww = wake_word.lower() in BUILTIN_WAKE_MODELS
        self.audio_hub = WakeWordAudioHub(
            feedback_lock=self.feedback_lock,
            config=CaptureConfig(
                wake_model=wake_word if self.use_builtin_oww else "hey_jarvis",
                wake_threshold=0.25,
                silence_tail_s=1.0,
            ),
        )
        self.vad = SpeechEndpointDetector(vad_threshold=0.35)

        self.hud = AiveraHUD(
            on_text_submit=self._on_hud_text,
            on_sleep_click=self._on_sleep_clicked,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_flag = False
        self._awake = False
        self._awaiting_passphrase = False
        self._pending_frame: np.ndarray | None = None
        self._session_id = f"hud-{uuid4().hex[:8]}"

    def start_background_loop(self) -> None:
        thread = threading.Thread(target=self._run_async_thread, daemon=True)
        thread.start()

    def stop(self) -> None:
        self._stop_flag = True
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.brain.flush_learning(), self._loop)
        self.cam.release()

    def _on_sleep_clicked(self) -> None:
        self._awake = False
        self._awaiting_passphrase = False
        self._pending_frame = None
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.brain.flush_learning(), self._loop)
        self.gate.revoke_lease()
        self.hud.sig_state.emit("restricted", "RESTRICTED · LOCKED")
        self.hud.sig_hide_hud.emit()

    def _on_hud_text(self, text: str) -> None:
        if self._loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._handle_hud_text_async(text), self._loop)

    async def _handle_hud_text_async(self, text: str) -> None:
        """Handle typed HUD input; wake, sleep, and secret passphrase are voice-only."""
        if not self._awake:
            self.hud.sig_message.emit(
                "A.I.V.E.R.A.",
                "Voice verification required. Please speak your wake or secret command.",
                "Voice-Only Security",
            )
            return

        if self.gate.is_sleep_command(text):
            self.hud.sig_message.emit(
                "A.I.V.E.R.A.",
                "Sleep command is voice-only. Please speak it to lock.",
                "Voice-Only Security",
            )
            return

        await self._handle_command_text(text, speak_out=True)

    def _run_async_thread(self) -> None:
        if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._voice_lifecycle())
        finally:
            loop.close()

    def _capture_vad_utterance(self, max_wait_s: float = 12.0, silence_tail_s: float = 0.95) -> bytes:
        """Listen via Silero VAD until speech finishes; returns PCM16 bytes."""
        max_wait_frames = int((max_wait_s * SAMPLE_RATE) / CHUNK_SAMPLES)
        silence_limit = max(1, int((silence_tail_s * SAMPLE_RATE) / CHUNK_SAMPLES))
        captured: list[np.ndarray] = []
        heard_speech = False
        silent_frames = 0

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_SAMPLES,
        ) as stream:
            for _ in range(max_wait_frames):
                if self._stop_flag:
                    return b""
                data, _ = stream.read(CHUNK_SAMPLES)
                frame = data[:, 0]
                if self.feedback_lock.is_muted():
                    continue
                is_sp = self.vad.is_speech(frame)
                if is_sp:
                    heard_speech = True
                    silent_frames = 0
                    captured.append(frame.copy())
                elif heard_speech:
                    captured.append(frame.copy())
                    silent_frames += 1
                    if silent_frames >= silence_limit:
                        break
        if not captured:
            return b""
        return np.concatenate(captured).astype(np.int16).tobytes()

    async def _wait_for_wake_pcm(self) -> bytes:
        """Wait silently until either built-in openWakeWord or custom wake phrase fires."""
        if self.use_builtin_oww:
            wav_bytes = await asyncio.to_thread(self.audio_hub.listen_once)
            # Strip 44-byte WAV header for raw PCM embedding
            return wav_bytes[44:] if len(wav_bytes) > 44 else b""

        # Custom wake phrase ('Wake up AIVERA') via fast Silero VAD + 0-quota local Whisper
        wake_prompt = f"{self.wake_word}. Hey AIVERA. Wake up AIVERA."
        while not self._stop_flag:
            pcm = await asyncio.to_thread(self._capture_vad_utterance, 3.0, 0.45)
            if not pcm:
                continue
            wav = pcm16_to_wav_bytes(pcm, SAMPLE_RATE)
            res = await asyncio.to_thread(
                self.standby_stt.transcribe_local_only, wav, wake_prompt, True
            )
            if res.text:
                print(f"[Standby Local]: {res.text}", flush=True)
            if matches_wake_phrase(res.text, self.wake_word):
                return pcm
        return b""

    async def _voice_lifecycle(self) -> None:
        # Pre-load local tiny Whisper only; keep webcam OFF while sleeping!
        if not self.use_builtin_oww:
            await asyncio.to_thread(self.standby_stt._get_local_model)

        while not self._stop_flag:
            if not self._awake:
                wake_pcm = await self._wait_for_wake_pcm()
                if self._stop_flag or not wake_pcm:
                    continue

                # 1. Open HUD immediately in Red Restriction Mode
                self.hud.sig_show_hud.emit()
                self.hud.sig_state.emit("restricted", "RESTRICTED · VERIFYING")

                # 2. Now open camera briefly to verify face, then release camera LED
                frame = await asyncio.to_thread(self.cam.capture_frame, 0.0)
                await asyncio.to_thread(self.cam.release)
                decision = self.gate.verify_wake(wake_pcm, frame)

                # 3. If camera unavailable / dark room / no face -> ask for voice-only secret sentence
                if not decision.authorized and decision.mode in (
                    "dark_room_need_passphrase",
                    "denied_no_face",
                ):
                    prompt = "Please speak your secret sentence."
                    self.hud.sig_state.emit("dark_room", "RESTRICTED · VOICE PASSPHRASE")
                    self.hud.sig_message.emit("A.I.V.E.R.A.", prompt, "Voice-Only Security")
                    await self.tts.speak(prompt, language="en")

                    pass_pcm = await asyncio.to_thread(self._capture_vad_utterance, 8.0, 0.65)
                    if pass_pcm:
                        pass_res = await self.stt.transcribe(pcm16_to_wav_bytes(pass_pcm, SAMPLE_RATE))
                        decision = self.gate.verify_wake(pass_pcm, frame, spoken_text=pass_res.text)

                if not decision.authorized:
                    self._awaiting_passphrase = False
                    self._pending_frame = None
                    self.hud.sig_state.emit("denied", "ACCESS DENIED")
                    self.hud.sig_message.emit("A.I.V.E.R.A.", decision.message, decision.mode)
                    await self.tts.speak(decision.message, language="en")
                    await asyncio.sleep(1.0)
                    self.hud.sig_state.emit("restricted", "RESTRICTED · LOCKED")
                    continue

                # Authorized! Unlock HUD from Restriction Mode
                self._awake = True
                badge = f"{decision.mode.upper()} ✓"
                self.hud.sig_state.emit("speaking", badge)
                self.hud.sig_message.emit("A.I.V.E.R.A.", decision.message, f"Voice {decision.voice_score}")
                await self.tts.speak(decision.message, language="en")
                self.hud.sig_state.emit("listening", "LISTENING")

            # Active session listening
            cmd_pcm = await asyncio.to_thread(self._capture_vad_utterance, 20.0)
            if not self._awake or self._stop_flag:
                continue
            if not cmd_pcm:
                # 20s idle check: verify owner presence; if walked away, lock & sleep
                if not self.gate.has_active_lease():
                    self._on_sleep_clicked()
                continue

            stt_res = await self.stt.transcribe(pcm16_to_wav_bytes(cmd_pcm, SAMPLE_RATE))
            if not stt_res.text:
                continue

            if not stt_res.is_english:
                notice = "Voice mode currently supports English only. Please speak in English, or type in Banglish."
                self.hud.sig_message.emit(
                    "A.I.V.E.R.A.",
                    notice,
                    f"Voice English-Only ({stt_res.language})",
                )
                self.hud.sig_state.emit("speaking", "ENGLISH ONLY")
                await self.tts.speak(notice, language="en")
                if self._awake:
                    self.hud.sig_state.emit("listening", "LISTENING")
                continue

            if self.gate.is_sleep_command(stt_res.text):
                self.hud.sig_message.emit("You", stt_res.text, "Sleep Command")
                self.hud.sig_state.emit("speaking", "SLEEPING")
                await self.tts.speak("Going to sleep.", language="en")
                self._on_sleep_clicked()
                continue

            self.gate.refresh_presence()
            await self._handle_command_text(stt_res.text, speak_out=True)

    async def _handle_command_text(self, text: str, speak_out: bool = True) -> None:
        if self.gate.is_sleep_command(text):
            self.hud.sig_message.emit("You", text, "Sleep Command")
            self._on_sleep_clicked()
            return

        self.hud.sig_message.emit("You", text, "")
        self.hud.sig_state.emit("thinking", "THINKING")
        sanitized = self.sanitizer.sanitize(text)
        reply = await self.brain.think(
            session_id=self._session_id,
            user_text=sanitized.text,
            event_id=uuid4().hex[:12],
            pipeline="hud",
            redacted_count=sanitized.redacted_count,
        )

        meta = f"[{reply.language.upper()}] {reply.model_used} · {reply.latency_ms} ms"
        if reply.tools_used:
            meta += f" · {', '.join(reply.tools_used)}"
        self.hud.sig_message.emit("A.I.V.E.R.A.", reply.reply, meta)
        self.hud.sig_state.emit("speaking", "SPEAKING")

        if speak_out:
            await self.tts.speak(reply.reply, language=reply.language)
        if self._awake:
            self.hud.sig_state.emit("listening", "LISTENING")


def run_hud_app() -> None:
    """Launch the PySide6 Futuristic Floating HUD + System Tray."""
    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    controller = AiveraHudController()
    tray = QSystemTrayIcon(_make_tray_icon(), parent=app)
    tray.setToolTip("A.I.V.E.R.A. — Standby")

    menu = QMenu()
    act_wake = QAction("Show HUD", menu)
    act_wake.triggered.connect(controller.hud.wake_show)
    act_sleep = QAction("Sleep HUD", menu)
    act_sleep.triggered.connect(controller._on_sleep_clicked)
    act_quit = QAction("Quit A.I.V.E.R.A.", menu)
    act_quit.triggered.connect(lambda: (controller.stop(), app.quit()))
    menu.addAction(act_wake)
    menu.addAction(act_sleep)
    menu.addSeparator()
    menu.addAction(act_quit)

    tray.setContextMenu(menu)
    tray.activated.connect(
        lambda reason: controller.hud.wake_show()
        if reason == QSystemTrayIcon.DoubleClick
        else None
    )
    tray.show()
    controller.hud._apply_state("restricted", "RESTRICTED · LOCKED")
    controller.hud._append_message(
        "A.I.V.E.R.A.",
        "Restriction Mode active. Identity verification required to unlock.",
        "Security Gate",
    )
    controller.hud.wake_show()

    controller.start_background_loop()
    sys.exit(app.exec())

