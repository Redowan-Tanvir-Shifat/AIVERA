"""Lightweight asyncio Pub/Sub Event Bus decoupling Edge clients from Core Brain."""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from uuid import uuid4


@dataclass(frozen=True)
class Event:
    """Immutable event passed across A.I.V.E.R.A.'s internal pub/sub bus."""

    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    source: str = "core"
    event_id: str = field(default_factory=lambda: uuid4().hex[:12])
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


EventHandler = Callable[[Event], Awaitable[None]]


class EventBus:
    """Asyncio-native pub/sub bus for concurrent pipelines (Command, Triage, Health)."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[EventHandler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        """Register an async handler for a topic (supports '*' wildcard)."""
        if handler not in self._subscribers[topic]:
            self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        """Remove a previously registered handler."""
        if handler in self._subscribers[topic]:
            self._subscribers[topic].remove(handler)

    async def publish(self, event: Event) -> int:
        """Dispatch an event concurrently to matching topic and wildcard handlers."""
        handlers = list(self._subscribers.get(event.topic, []))
        if event.topic != "*":
            handlers.extend(self._subscribers.get("*", []))

        if not handlers:
            return 0

        await asyncio.gather(*(handler(event) for handler in handlers), return_exceptions=False)
        return len(handlers)

