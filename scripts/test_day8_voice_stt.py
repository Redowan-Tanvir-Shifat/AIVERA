"""Interactive Day 8 Voice-to-Brain Test (Wake Word -> Silero VAD -> Groq STT -> Brain)."""

import asyncio

from rich.console import Console
from rich.panel import Panel

from aivera.brain.orchestrator import BrainOrchestrator
from aivera.core.config import get_settings
from aivera.core.telemetry import TelemetryService
from aivera.edge.audio import CaptureConfig, WakeWordAudioHub
from aivera.edge.stt import BanglishSpeechToText
from aivera.mcp.host import MCPToolHost
from aivera.mcp.memory_tools import register_core_tools
from aivera.memory.database import LocalDatabase
from aivera.memory.embeddings import MultilingualEmbedder
from aivera.memory.store import HybridSQLiteMemoryStore
from aivera.memory.working import WorkingMemory

console = Console()


async def main() -> None:
    settings = get_settings()
    db = LocalDatabase(settings.db_path)
    telemetry = TelemetryService(db)
    store = HybridSQLiteMemoryStore(db, MultilingualEmbedder())
    mcp_host = MCPToolHost(telemetry)
    register_core_tools(mcp_host, store)
    brain = BrainOrchestrator(
        settings,
        WorkingMemory(settings.aivera_working_memory_turns),
        telemetry,
        memory_store=store,
        mcp_host=mcp_host,
    )
    stt = BanglishSpeechToText(settings)
    hub = WakeWordAudioHub(config=CaptureConfig(wake_model="hey_jarvis", wake_threshold=0.25))
    hub._get_oww()

    console.print("[cyan]Say 'Hey Jarvis', then speak your question in English or Banglish...[/cyan]")
    wav_bytes = await asyncio.to_thread(
        hub.listen_once,
        on_wake=lambda: console.print("[bold green]Wake detected! Listening...[/bold green]"),
    )

    console.print("[dim]Transcribing speech...[/dim]")
    stt_res = await stt.transcribe(wav_bytes)
    console.print(f"[bold]You (spoken -> {stt_res.provider}, {stt_res.latency_ms} ms):[/bold] {stt_res.text}")

    if not stt_res.text:
        console.print("[yellow]No speech detected.[/yellow]")
        return

    reply = await brain.think("voice-session", stt_res.text, "ev-voice-1")
    console.print(
        Panel(
            reply.reply,
            title="A.I.V.E.R.A.",
            subtitle=f"[{reply.language.upper()}] {reply.model_used} | {reply.latency_ms} ms",
            border_style="cyan",
        )
    )


if __name__ == "__main__":
    if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())

