"""Tier 1 Working Memory: rolling 15-turn RAM context buffer per session."""

from collections import defaultdict, deque
from typing import Literal


class WorkingMemory:
    """Keeps the last N conversation turns in RAM for pronoun & follow-up resolution."""

    def __init__(self, max_turns: int = 15) -> None:
        self.max_turns = max_turns
        # Each turn is 2 messages (user + assistant), so store 2 * max_turns messages.
        self._sessions: dict[str, deque[dict[str, str]]] = defaultdict(
            lambda: deque(maxlen=self.max_turns * 2)
        )

    def add_message(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
    ) -> None:
        """Append a message to the session's rolling RAM buffer."""
        self._sessions[session_id].append({"role": role, "content": content})

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return ordered message list ready for LLM chat completion."""
        return list(self._sessions[session_id])

    def clear(self, session_id: str) -> None:
        """Clear a session's working memory."""
        self._sessions.pop(session_id, None)

