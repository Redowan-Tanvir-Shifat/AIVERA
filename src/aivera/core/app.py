"""Headless FastAPI + WebSocket micro-kernel for A.I.V.E.R.A."""

from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from aivera import __version__
from aivera.brain.learning import BanglishLearningEngine
from aivera.brain.orchestrator import BrainOrchestrator
from aivera.core.autonomy import AutonomyLevel
from aivera.core.config import Settings, get_settings
from aivera.core.events import Event, EventBus
from aivera.core.sanitizer import SecretSanitizer
from aivera.core.telemetry import TelemetryService
from aivera.mcp.host import MCPToolHost
from aivera.mcp.memory_tools import register_core_tools
from aivera.memory.compactor import MemoryCompactor
from aivera.memory.database import LocalDatabase
from aivera.memory.embeddings import Embedder, MultilingualEmbedder
from aivera.memory.store import HybridSQLiteMemoryStore, MemoryStore
from aivera.memory.working import WorkingMemory


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    """Build and configure the headless A.I.V.E.R.A. FastAPI application."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    bus = EventBus()
    db = LocalDatabase(cfg.db_path)
    telemetry = TelemetryService(db)
    sanitizer = SecretSanitizer()
    working_memory = WorkingMemory(max_turns=cfg.aivera_working_memory_turns)
    memory_store: MemoryStore = HybridSQLiteMemoryStore(db, embedder or MultilingualEmbedder())
    compactor = MemoryCompactor(db, memory_store)
    learning_engine = BanglishLearningEngine(db, cfg.models_dir, cfg.banglish_dataset_path)
    mcp_host = MCPToolHost(telemetry)
    register_core_tools(mcp_host, memory_store, learning_engine=learning_engine)
    brain = BrainOrchestrator(
        cfg,
        working_memory,
        telemetry,
        memory_store=memory_store,
        mcp_host=mcp_host,
        learning_engine=learning_engine,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.bus = bus
        app.state.db = db
        app.state.telemetry = telemetry
        app.state.sanitizer = sanitizer
        app.state.working_memory = working_memory
        app.state.memory_store = memory_store
        app.state.learning_engine = learning_engine
        app.state.mcp_host = mcp_host
        app.state.brain = brain
        await bus.publish(Event(topic="system.started", payload={"version": __version__}))
        yield
        await brain.flush_learning()
        await bus.publish(Event(topic="system.stopping", payload={}))

    app = FastAPI(
        title="A.I.V.E.R.A. Core",
        description="Local-First, Banglish-Native Hybrid Desktop AI Micro-Kernel",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.bus = bus
    app.state.db = db
    app.state.telemetry = telemetry
    app.state.sanitizer = sanitizer
    app.state.working_memory = working_memory
    app.state.memory_store = memory_store
    app.state.learning_engine = learning_engine
    app.state.mcp_host = mcp_host
    app.state.brain = brain

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Verify headless daemon status and key configuration readiness."""
        return {
            "status": "ok",
            "service": "aivera-core",
            "version": __version__,
            "env": cfg.aivera_env,
            "db_path": str(cfg.db_path),
            "models": {
                "primary": cfg.aivera_primary_model,
                "fallback": cfg.aivera_fallback_model,
            },
            "keys_configured": {
                "gemini": bool(cfg.gemini_api_key),
                "groq": bool(cfg.groq_api_key),
                "tavily": bool(cfg.tavily_api_key),
            },
        }

    @app.get("/telemetry/summary")
    async def telemetry_summary() -> dict[str, Any]:
        """Expose local SQLite unit-economics & audit summary."""
        return telemetry.get_summary()

    @app.get("/memory/stats")
    async def memory_stats() -> dict[str, Any]:
        """Expose local 3-tier hybrid memory counts."""
        return memory_store.stats()

    @app.post("/memory/compact")
    async def memory_compact() -> dict[str, Any]:
        """Run zero-bloat memory deduplication & expired cache pruning."""
        report = compactor.run()
        return {
            "pruned_cache_rows": report.pruned_cache_rows,
            "removed_duplicates": report.removed_duplicates,
            "remaining_memories": report.remaining_memories,
            "latency_ms": report.latency_ms,
        }

    class TeachRequest(BaseModel):
        phrase: str
        meaning: str
        canonical: str = ""
        intent_hint: str = ""

    @app.get("/learning/stats")
    async def learning_stats() -> dict[str, Any]:
        """Expose Combined Banglish Learning Engine metrics & local ms speed."""
        return learning_engine.stats()

    @app.post("/learning/teach")
    async def learning_teach(req: TeachRequest) -> dict[str, Any]:
        """Directly teach A.I.V.E.R.A. a verified Banglish word or phrase."""
        status = learning_engine.teach_term(
            variant=req.phrase,
            meaning=req.meaning,
            canonical=req.canonical,
            intent_hint=req.intent_hint,
            verified=True,
        )
        return {"status": status, "phrase": req.phrase, "meaning": req.meaning}

    @app.get("/mcp/tools")
    async def mcp_tools() -> dict[str, Any]:
        """List registered in-process FastMCP tools and autonomy levels."""
        return {"tools": mcp_host.list_tools()}

    @app.websocket("/ws/console")
    async def console_ws(websocket: WebSocket) -> None:
        """Bidirectional WebSocket interface for CLI, Tauri UI, and future clients."""
        await websocket.accept()
        session_id = uuid4().hex[:12]
        await websocket.send_json(
            {
                "type": "welcome",
                "session_id": session_id,
                "message": "A.I.V.E.R.A. Core online. Ready for English & Banglish commands.",
                "version": __version__,
            }
        )

        try:
            while True:
                data = await websocket.receive_json()
                user_text = str(data.get("text", "")).strip()
                if not user_text:
                    await websocket.send_json({"type": "error", "message": "Empty command."})
                    continue

                sanitized = sanitizer.sanitize(user_text)
                event = Event(
                    topic="user.command",
                    source="ws.console",
                    payload={
                        "session_id": session_id,
                        "text": sanitized.text,
                        "redacted_count": sanitized.redacted_count,
                        "autonomy": AutonomyLevel.LEVEL_0_READ_ONLY.value,
                    },
                )
                await bus.publish(event)

                result = await brain.think(
                    session_id=session_id,
                    user_text=sanitized.text,
                    event_id=event.event_id,
                    pipeline="command",
                    confirmed=bool(data.get("confirmed", False)),
                    redacted_count=sanitized.redacted_count,
                )

                await websocket.send_json(
                    {
                        "type": "reply",
                        "event_id": event.event_id,
                        "session_id": session_id,
                        "text": result.reply,
                        "language": result.language,
                        "intent": result.intent,
                        "model": result.model_used,
                        "tools_used": result.tools_used,
                        "confirmation_required": result.confirmation_required,
                        "redacted_count": sanitized.redacted_count,
                        "preprocess_ms": result.preprocess_ms,
                        "latency_ms": result.latency_ms,
                        "tokens": {
                            "prompt": result.prompt_tokens,
                            "completion": result.completion_tokens,
                        },
                        "autonomy_level": AutonomyLevel.LEVEL_0_READ_ONLY.name,
                    }
                )
        except WebSocketDisconnect:
            working_memory.clear(session_id)
            await bus.publish(Event(topic="client.disconnected", source="ws.console"))

    return app


app = create_app()
