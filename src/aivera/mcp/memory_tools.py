"""Built-in Day 5 MCP tools: persistent Banglish/EN memory & local Dhaka time."""

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from aivera.core.autonomy import AutonomyLevel
from aivera.mcp.host import MCPToolHost, RegisteredTool
from aivera.memory.store import MemoryStore

if TYPE_CHECKING:
    from aivera.brain.learning import BanglishLearningEngine


def _dhaka_now() -> datetime:
    """Return current Asia/Dhaka time even on Windows without tzdata installed."""
    try:
        return datetime.now(ZoneInfo("Asia/Dhaka"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=6), name="Asia/Dhaka"))


def register_core_tools(
    host: MCPToolHost,
    memory_store: MemoryStore,
    learning_engine: "BanglishLearningEngine | None" = None,
) -> None:
    """Register foundational memory, Banglish learning, and system tools."""

    def remember_fact(
        content: str,
        category: str = "general",
        language: str = "en",
    ) -> str:
        """Save an important fact, preference, contact, or note permanently to local SSD."""
        item = memory_store.remember(content=content, category=category, language=language)
        return f"Saved memory #{item.id} [{item.category}]: {item.content}"

    def recall_memories(query: str, top_k: int = 5) -> str:
        """Search permanent SSD memories using hybrid Banglish/English semantic + keyword recall."""
        items = memory_store.recall(query=query, top_k=top_k)
        if not items:
            return "No matching memories found."
        return "\n".join(f"- (#{m.id}, {m.category}) {m.content}" for m in items)

    def forget_memory(query: str) -> str:
        """Delete the closest matching memory from local SSD (Level 2 confirmation required)."""
        removed = memory_store.forget_matching(query=query)
        if removed:
            return f"Deleted {removed} matching memory for '{query}'."
        return f"No matching memory found to delete for '{query}'."

    def get_current_time(timezone_name: str = "Asia/Dhaka") -> str:
        """Return the current local date and time (defaults to Asia/Dhaka)."""
        try:
            now = datetime.now(ZoneInfo(timezone_name))
        except Exception:
            now = _dhaka_now()
            timezone_name = "Asia/Dhaka"
        return f"{now.strftime('%Y-%m-%d %I:%M %p')} ({timezone_name})"

    host.register(
        RegisteredTool(
            name="remember_fact",
            description="Save a user preference, fact, contact note, or instruction permanently to local SSD memory.",
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "The distilled fact to remember."},
                    "category": {
                        "type": "string",
                        "description": "Category such as preference, contact, project, or general.",
                    },
                    "language": {
                        "type": "string",
                        "enum": ["en", "banglish", "bn"],
                        "description": "Language of the fact.",
                    },
                },
                "required": ["content"],
            },
            handler=remember_fact,
            autonomy_level=AutonomyLevel.LEVEL_1_LOCAL_AUDIT,
            tags=("core", "remember", "save", "note", "mone", "rakho", "memory", "prefer"),
        )
    )

    host.register(
        RegisteredTool(
            name="recall_memories",
            description="Search permanent SSD memories for past user preferences, contacts, or facts.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in English or Banglish."},
                    "top_k": {"type": "integer", "description": "Max results (default 5)."},
                },
                "required": ["query"],
            },
            handler=recall_memories,
            autonomy_level=AutonomyLevel.LEVEL_0_READ_ONLY,
            tags=("core", "recall", "remember", "memory", "what", "ki", "kothay"),
        )
    )

    host.register(
        RegisteredTool(
            name="forget_memory",
            description="Delete a stored memory matching the user's description. Requires Level 2 confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Description of the memory to delete."},
                },
                "required": ["query"],
            },
            handler=forget_memory,
            autonomy_level=AutonomyLevel.LEVEL_2_CONFIRM_REQUIRED,
            tags=("forget", "delete", "remove", "bhule", "muccho"),
        )
    )

    host.register(
        RegisteredTool(
            name="get_current_time",
            description="Get the exact current local date and time in Asia/Dhaka or another timezone.",
            parameters={
                "type": "object",
                "properties": {
                    "timezone_name": {"type": "string", "description": "IANA timezone name."},
                },
            },
            handler=get_current_time,
            autonomy_level=AutonomyLevel.LEVEL_0_READ_ONLY,
            tags=("core", "time", "date", "today", "ajke", "koyta", "koita", "clock"),
        )
    )

    if learning_engine is not None:
        def teach_banglish(
            phrase: str,
            meaning: str,
            canonical: str = "",
            intent_hint: str = "",
        ) -> str:
            """Permanently teach A.I.V.E.R.A. a Banglish word, spelling variant, or slang meaning."""
            status = learning_engine.teach_term(
                variant=phrase,
                meaning=meaning,
                canonical=canonical,
                intent_hint=intent_hint,
                verified=True,
            )
            return f"Learned Banglish phrase '{phrase}' -> '{meaning}' (status={status})."

        host.register(
            RegisteredTool(
                name="teach_banglish",
                description="Save a Banglish word, slang phrase, or phonetic variant and its meaning permanently.",
                parameters={
                    "type": "object",
                    "properties": {
                        "phrase": {"type": "string", "description": "The Banglish word or phrase."},
                        "meaning": {"type": "string", "description": "What the phrase means in English/Banglish."},
                        "canonical": {"type": "string", "description": "Optional standard Banglish spelling."},
                        "intent_hint": {"type": "string", "description": "Optional intent hint (e.g. urgent_alert, casual_low, time_query)."},
                    },
                    "required": ["phrase", "meaning"],
                },
                handler=teach_banglish,
                autonomy_level=AutonomyLevel.LEVEL_1_LOCAL_AUDIT,
                tags=("teach", "learn", "banglish", "slang", "mane", "meaning", "shabdo"),
            )
        )

