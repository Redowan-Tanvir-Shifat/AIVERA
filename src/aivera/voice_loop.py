"""Full Voice-In / Voice-Out Pipeline Orchestrator (Days 7-9)."""

import asyncio
from uuid import uuid4

from rich.console import Console
from rich.panel import Panel

from aivera.brain.learning import BanglishLearningEngine
from aivera.brain.orchestrator import BrainOrchestrator
from aivera.core.config import Settings, get_settings
from aivera.core.sanitizer import SecretSanitizer
from aivera.core.telemetry import TelemetryService
from aivera.edge.audio import AudioFeedbackLock, CaptureConfig, WakeWordAudioHub
from aivera.edge.stt import BanglishSpeechToText
from aivera.edge.tts import BilingualSpeechEngine
from aivera.mcp.host import MCPToolHost
from aivera.mcp.memory_tools import register_core_tools
from aivera.memory.database import LocalDatabase
from aivera.memory.embeddings import MultilingualEmbedder
from aivera.memory.store import HybridSQLiteMemoryStore
from aivera.memory.working import WorkingMemory

console = Console()


async def run_voice_assistant(settings: Settings | None = None, single_turn: bool = False) -> None:
    """Run the complete Wake Word -> VAD -> Banglish STT -> Brain -> TTS loop."""
    cfg = settings or get_settings()
    db = LocalDatabase(cfg.db_path)
    telemetry = TelemetryService(db)
    sanitizer = SecretSanitizer()
    store = HybridSQLiteMemoryStore(db, MultilingualEmbedder())
    learning_engine = BanglishLearningEngine(db, cfg.models_dir, cfg.banglish_dataset_path)
    mcp_host = MCPToolHost(telemetry)
    register_core_tools(mcp_host, store, learning_engine=learning_engine)
    brain = BrainOrchestrator(
        cfg,
        WorkingMemory(cfg.aivera_working_memory_turns),
        telemetry,
        memory_store=store,
        mcp_host=mcp_host,
        learning_engine=learning_engine,
    )

    feedback_lock = AudioFeedbackLock(cooldown_ms=400)
    audio_hub = WakeWordAudioHub(
        feedback_lock=feedback_lock,
        config=CaptureConfig(wake_model="hey_jarvis", wake_threshold=0.25),
    )
    audio_hub._get_oww()
    stt = BanglishSpeechToText(cfg)
    tts = BilingualSpeechEngine(feedback_lock=feedback_lock)
    session_id = f"voice-{uuid4().hex[:8]}"

    console.print(
        Panel(
            "[bold cyan]A.I.V.E.R.A. Full Voice Assistant Online[/bold cyan]\n"
            "Say [green]'Hey Jarvis'[/green] then speak in English or Banglish. Press Ctrl+C to exit.",
            border_style="cyan",
        )
    )

    while True:
        console.print("[dim]Listening for 'Hey Jarvis'...[/dim]")
        wav_bytes = await asyncio.to_thread(
            audio_hub.listen_once,
            on_wake=lambda: console.print("[bold green]Wake detected! Listening...[/bold green]"),
        )
        stt_res = await stt.transcribe(wav_bytes)
        if not stt_res.text:
            console.print("[dim]No speech detected.[/dim]")
            if single_turn:
                break
            continue

        console.print(f"[bold]You ({stt_res.provider}, {stt_res.latency_ms} ms):[/bold] {stt_res.text}")
        sanitized = sanitizer.sanitize(stt_res.text)
        reply = await brain.think(session_id, sanitized.text, uuid4().hex[:12], pipeline="voice")

        console.print(
            Panel(
                reply.reply,
                title="A.I.V.E.R.A.",
                subtitle=f"[{reply.language.upper()}] {reply.model_used} | {reply.latency_ms} ms",
                border_style="cyan",
            )
        )
        await tts.speak(reply.reply, language=reply.language, loud=False)

        if single_turn:
            break

