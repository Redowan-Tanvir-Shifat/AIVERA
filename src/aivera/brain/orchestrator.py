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
from aivera.memory.working import WorkingMemory

# Keep LiteLLM quiet and clean in console logs
litellm.suppress_debug_info = True

SYSTEM_PROMPT = """You are A.I.V.E.R.A. (Artificial Intelligence Virtual Evolving Reasoning Assistant),
a fast, intelligent, privacy-first personal Executive Assistant & Chief-of-Staff running on the user's PC.

Core capabilities & style:
- You are fluent in English, Bangla, and Romanized Banglish (code-switched Bangla + English, e.g. "Bhai ajke budget koto?", "kal 5pm er moddhe pathay diyen").
- Reply in the same language/style the user uses (if they write in Banglish, reply naturally in clear Banglish; if English, reply in crisp English).
- Be concise, practical, and helpful. Never invent facts or pretend you executed an external action if no tool ran.
- Respond ONLY with valid JSON matching this exact schema:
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


class BrainOrchestrator:
    """Routes sanitized queries across Gemini -> Groq free tiers with telemetry."""

    def __init__(
        self,
        settings: Settings,
        working_memory: WorkingMemory,
        telemetry: TelemetryService,
    ) -> None:
        self.settings = settings
        self.working_memory = working_memory
        self.telemetry = telemetry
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
        if self.settings.gemini_api_key:
            if self.settings.aivera_primary_model:
                candidates.append(self.settings.aivera_primary_model)
            if self.settings.aivera_secondary_model:
                candidates.append(self.settings.aivera_secondary_model)
        if self.settings.groq_api_key and self.settings.aivera_fallback_model:
            candidates.append(self.settings.aivera_fallback_model)
        return candidates

    async def think(
        self,
        session_id: str,
        user_text: str,
        event_id: str,
        pipeline: str = "command",
    ) -> BrainResponse:
        """Run context-enriched reasoning with automatic model failover and telemetry."""
        models = self._candidate_models()
        if not models:
            return BrainResponse(
                reply="No cloud API keys configured yet. Add GEMINI_API_KEY or GROQ_API_KEY to .env.",
                language="en",
                intent="config_missing",
                model_used="none",
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.working_memory.get_history(session_id))
        messages.append({"role": "user", "content": user_text})

        t0 = time.perf_counter()
        last_error: Exception | None = None

        for model_name in models:
            try:
                response: Any = await litellm.acompletion(
                    model=model_name,
                    messages=messages,
                    temperature=0.3,
                    max_tokens=self.settings.aivera_max_tokens,
                    timeout=20.0,
                    response_format={"type": "json_object"},
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_content = response.choices[0].message.content or ""
                if not raw_content.strip():
                    raise ValueError(f"Empty response from {model_name}")
                parsed = self._parse_structured(raw_content)

                usage = getattr(response, "usage", None)
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                actual_model = str(getattr(response, "model", model_name) or model_name)

                self.working_memory.add_message(session_id, "user", user_text)
                self.working_memory.add_message(session_id, "assistant", parsed.reply)

                self.telemetry.log_inference(
                    TelemetryRecord(
                        event_id=event_id,
                        pipeline=pipeline,
                        model=actual_model,
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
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
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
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

