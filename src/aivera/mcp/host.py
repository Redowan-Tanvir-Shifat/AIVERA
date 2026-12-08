"""Dynamic In-Process FastMCP Host (Invariant 6 & Invariant 8)."""

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from fastmcp import FastMCP

from aivera.core.autonomy import AutonomyLevel, requires_confirmation
from aivera.core.telemetry import TelemetryService


@dataclass(frozen=True)
class RegisteredTool:
    """Metadata and handler for a single in-process MCP tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    autonomy_level: AutonomyLevel = AutonomyLevel.LEVEL_0_READ_ONLY
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_openai_tool(self) -> dict[str, Any]:
        """Format tool schema for LiteLLM / OpenAI-compatible function calling."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolExecutionResult:
    """Result of executing an MCP tool through the Autonomy Gate."""

    tool_name: str
    ok: bool
    output: str
    autonomy_level: AutonomyLevel
    requires_confirmation: bool = False


class MCPToolHost:
    """In-process FastMCP-backed tool registry with dynamic intent filtering & autonomy."""

    def __init__(self, telemetry: TelemetryService) -> None:
        self.telemetry = telemetry
        self.fastmcp = FastMCP("AIVERA-InProcess-MCP")
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        """Register a tool both in our dynamic router and in the FastMCP server."""
        self._tools[tool.name] = tool
        self.fastmcp.tool(name=tool.name, description=tool.description)(tool.handler)

    def list_tools(self) -> list[dict[str, Any]]:
        """Return metadata for all registered tools."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "autonomy_level": t.autonomy_level.name,
                "tags": list(t.tags),
            }
            for t in self._tools.values()
        ]

    def select_tools(self, query: str, max_tools: int = 5) -> list[RegisteredTool]:
        """Dynamically select up to max_tools relevant to the user's query (Invariant 6)."""
        q_lower = query.lower()
        scored: list[tuple[int, RegisteredTool]] = []

        for tool in self._tools.values():
            score = 0
            for tag in tool.tags:
                if tag.lower() in q_lower:
                    score += 2
            if tool.name.replace("_", " ") in q_lower:
                score += 3
            if "core" in tool.tags:
                score += 1
            scored.append((score, tool))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [tool for _, tool in scored[:max_tools]]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | str,
        event_id: str,
        confirmed: bool = False,
    ) -> ToolExecutionResult:
        """Execute a tool while enforcing 3-Level Autonomy & audit logging."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Unknown tool: {name}",
                autonomy_level=AutonomyLevel.LEVEL_0_READ_ONLY,
            )

        if requires_confirmation(tool.autonomy_level) and not confirmed:
            self.telemetry.log_audit(
                event_id=event_id,
                action_name=name,
                level=tool.autonomy_level,
                confirmed=False,
                summary=f"Blocked pending confirmation: {name}",
            )
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Confirmation required before executing Level 2 action '{name}'. Ask the user to confirm.",
                autonomy_level=tool.autonomy_level,
                requires_confirmation=True,
            )

        args_dict: dict[str, Any]
        if isinstance(arguments, str):
            try:
                args_dict = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                args_dict = {}
        else:
            args_dict = dict(arguments)

        try:
            raw_res = tool.handler(**args_dict)
            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
            output_str = raw_res if isinstance(raw_res, str) else json.dumps(raw_res, ensure_ascii=False)

            if tool.autonomy_level >= AutonomyLevel.LEVEL_1_LOCAL_AUDIT:
                self.telemetry.log_audit(
                    event_id=event_id,
                    action_name=name,
                    level=tool.autonomy_level,
                    confirmed=confirmed or (tool.autonomy_level == AutonomyLevel.LEVEL_1_LOCAL_AUDIT),
                    summary=f"Executed {name}({list(args_dict.keys())})",
                )

            return ToolExecutionResult(
                tool_name=name,
                ok=True,
                output=output_str,
                autonomy_level=tool.autonomy_level,
            )
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Tool '{name}' failed: {exc}",
                autonomy_level=tool.autonomy_level,
            )

