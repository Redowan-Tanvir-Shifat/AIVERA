"""Provider-agnostic Cognitive Brain using LiteLLM with cascading free-tier failover."""

import json
import os
import time
from typing import Any, Literal

# Prevent LiteLLM from fetching remote pricing JSON on offline/sandboxed startups
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from pydantic import BaseModel, Field

from aivera.core.config import Settings
from aivera.core.telemetry import TelemetryRecord, TelemetryService
from aivera.mcp.host import MCPToolHost
from aivera.memory.store import MemoryStore
from aivera.memory.working import WorkingMemory

# Keep LiteLLM quiet and clean in console logs
litellm.suppress_debug_info = True

SYSTEM_PROMPT = """You are A.I.V.E.R.A. (Artificial Intelligence Virtual Evolving Reasoning Assistant),
a fast, intelligent, privacy-first personal Executive Assistant & Chief-of-Staff running on the user's PC.

Core capabilities & style:
- You are fluent in English, Bangla, and Romanized Banglish (code-switched Bangla + English, e.g. "Bhai ajke budget koto?", "kal 5pm er moddhe pathay diyen").
- Speech-to-text transcripts may occasionally contain phonetic Devanagari or Bengali approximations of Banglish; interpret the phonetic meaning naturally and always reply in clean English or Romanized Banglish.
- Reply in the same language/style the user uses (if they write in Banglish, reply naturally in clear Banglish; if English, reply in crisp English).
- Be concise, practical, and helpful. Never invent facts or pretend you executed an external action if no tool ran.
- When a provided tool (e.g. get_current_time, remember_fact, recall_memories) can answer or fulfill the request, ALWAYS call the tool first instead of saying "one second" or guessing.
- Once all needed tool calls are done, respond ONLY with valid JSON matching this exact schema:
  {"reply": "<your response>", "language": "en"|"banglish"|"bn", "intent": "<short_intent_tag>"}
"""


class BrainResponse(BaseModel):
    """Structured output validated by Pydantic for reliable downstream routing."""

    reply: str = Field(..., min_length=1)
    language: Literal["en", "banglish", "bn"] = "en"
    intent: str = "general_chat"
    model_used: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tools_used: list[str] = Field(default_factory=list)
    confirmation_required: bool = False


class BrainOrchestrator:
    """Routes sanitized queries across Gemini -> Groq free tiers with telemetry."""

    def __init__(
        self,
        settings: Settings,
        working_memory: WorkingMemory,
        telemetry: TelemetryService,
        memory_store: MemoryStore | None = None,
        mcp_host: MCPToolHost | None = None,
    ) -> None:
        self.settings = settings
        self.working_memory = working_memory
        self.telemetry = telemetry
        self.memory_store = memory_store
        self.mcp_host = mcp_host
        self._sync_provider_env()

    def _sync_provider_env(self) -> None:
        """Expose configured API keys to LiteLLM without mutating unrelated env vars."""
        if self.settings.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = self.settings.gemini_api_key
        if self.settings.groq_api_key:
            os.environ["GROQ_API_KEY"] = self.settings.groq_api_key

    def _candidate_models(self) -> list[str]:
        """Build ordered list of configured cloud models for cascading failover."""
        candidates: list[str] = []
        for model in (
            self.settings.aivera_primary_model,
            self.settings.aivera_secondary_model,
            self.settings.aivera_fallback_model,
        ):
            if not model:
                continue
            if model.startswith("gemini/") and self.settings.gemini_api_key:
                candidates.append(model)
            elif model.startswith("groq/") and self.settings.groq_api_key:
                candidates.append(model)
        return candidates

    async def think(
        self,
        session_id: str,
        user_text: str,
        event_id: str,
        pipeline: str = "command",
        confirmed: bool = False,
    ) -> BrainResponse:
        """Run context-enriched reasoning with dynamic MCP tools, failover, and telemetry."""
        models = self._candidate_models()
        if not models:
            return BrainResponse(
                reply="No cloud API keys configured yet. Add GEMINI_API_KEY or GROQ_API_KEY to .env.",
                language="en",
                intent="config_missing",
                model_used="none",
            )

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if self.memory_store is not None:
            recalled = self.memory_store.recall(user_text, top_k=5)
            if recalled:
                mem_lines = "\n".join(f"- [{m.category}] {m.content}" for m in recalled)
                messages.append(
                    {
                        "role": "system",
                        "content": f"Relevant long-term memories about the user:\n{mem_lines}",
                    }
                )
        messages.extend(self.working_memory.get_history(session_id))
        messages.append({"role": "user", "content": user_text})

        tool_schemas: list[dict[str, Any]] | None = None
        if self.mcp_host is not None:
            selected = self.mcp_host.select_tools(user_text, max_tools=5)
            if selected:
                tool_schemas = [t.to_openai_tool() for t in selected]

        t0 = time.perf_counter()
        last_error: Exception | None = None

        for model_name in models:
            try:
                call_kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": list(messages),
                    "temperature": 0.3,
                    "max_tokens": self.settings.aivera_max_tokens,
                    "timeout": 12.0,
                }
                if tool_schemas:
                    call_kwargs["tools"] = tool_schemas
                else:
                    call_kwargs["response_format"] = {"type": "json_object"}

                response: Any = await litellm.acompletion(**call_kwargs)
                msg = response.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None) or []

                tools_used: list[str] = []
                confirmation_required = False
                total_prompt_tokens = int(getattr(getattr(response, "usage", None), "prompt_tokens", 0) or 0)
                total_completion_tokens = int(
                    getattr(getattr(response, "usage", None), "completion_tokens", 0) or 0
                )

                if tool_calls and self.mcp_host is not None:
                    convo = list(messages)
                    convo.append(
                        {
                            "role": "assistant",
                            "content": getattr(msg, "content", None) or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in tool_calls
                            ],
                        }
                    )
                    for tc in tool_calls:
                        t_res = await self.mcp_host.execute(
                            name=tc.function.name,
                            arguments=tc.function.arguments,
                            event_id=event_id,
                            confirmed=confirmed,
                        )
                        tools_used.append(tc.function.name)
                        if t_res.requires_confirmation:
                            confirmation_required = True
                        convo.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": t_res.output,
                            }
                        )

                    followup: Any = await litellm.acompletion(
                        model=model_name,
                        messages=convo,
                        temperature=0.3,
                        max_tokens=self.settings.aivera_max_tokens,
                        timeout=12.0,
                    )
                    f_usage = getattr(followup, "usage", None)
                    total_prompt_tokens += int(getattr(f_usage, "prompt_tokens", 0) or 0)
                    total_completion_tokens += int(getattr(f_usage, "completion_tokens", 0) or 0)
                    raw_content = followup.choices[0].message.content or ""
                    actual_model = str(getattr(followup, "model", model_name) or model_name)
                else:
                    raw_content = getattr(msg, "content", None) or ""
                    actual_model = str(getattr(response, "model", model_name) or model_name)

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if not raw_content.strip():
                    raise ValueError(f"Empty response from {model_name}")
                parsed = self._parse_structured(raw_content)

                self.working_memory.add_message(session_id, "user", user_text)
                self.working_memory.add_message(session_id, "assistant", parsed.reply)

                self.telemetry.log_inference(
                    TelemetryRecord(
                        event_id=event_id,
                        pipeline=pipeline,
                        model=actual_model,
                        latency_ms=latency_ms,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        estimated_cost_usd=0.0,
                        status="ok",
                    )
                )

                return BrainResponse(
                    reply=parsed.reply,
                    language=parsed.language,
                    intent=parsed.intent,
                    model_used=actual_model,
                    latency_ms=latency_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    tools_used=tools_used,
                    confirmation_required=confirmation_required,
                )
            except Exception as exc:  # Fail over to next provider on 429, timeout, or API error
                last_error = exc
                continue

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.telemetry.log_inference(
            TelemetryRecord(
                event_id=event_id,
                pipeline=pipeline,
                model="failover-exhausted",
                latency_ms=latency_ms,
                status=f"error:{type(last_error).__name__ if last_error else 'unknown'}",
            )
        )
        return BrainResponse(
            reply="All cloud AI providers are currently rate-limited or unreachable. Please try again in a moment.",
            language="en",
            intent="provider_unavailable",
            model_used="fallback-offline",
            latency_ms=latency_ms,
        )

    def _parse_structured(self, raw: str) -> BrainResponse:
        """Parse JSON output into BrainResponse, falling back cleanly to plain text."""
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
            return BrainResponse(
                reply=str(data.get("reply") or text),
                language=data.get("language", "en")
                if data.get("language") in ("en", "banglish", "bn")
                else "en",
                intent=str(data.get("intent") or "general_chat"),
            )
        except Exception:
            return BrainResponse(reply=raw.strip() or "I received an empty response.", language="en")

