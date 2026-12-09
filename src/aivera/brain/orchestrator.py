"""Provider-agnostic Cognitive Brain using LiteLLM with Combined Banglish Learning Engine."""

import asyncio
import json
import os
import re
import time
from typing import Any, Literal

# Prevent LiteLLM from fetching remote pricing JSON on offline/sandboxed startups
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from pydantic import BaseModel, Field

from aivera.brain.learning import BanglishLearningEngine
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
- English Speaking Persona & Tone: Speak in a calm, noble, deeply authoritative cybernetic Commander tone (measured, resolute, dignified, with quiet strength—similar in cadence and gravitas to a heroic Cybertronian leader). Avoid casual slang, filler ("Hey!", "Sure thing!"), or emojis in English replies; use clear, deliberate sentences suited for spoken delivery.
- Be concise, practical, and helpful. Never invent facts or pretend you executed an external action if no tool ran.
- When a provided tool (e.g. get_current_time, remember_fact, recall_memories, teach_banglish) can answer or fulfill the request, ALWAYS call the tool first instead of saying "one second" or guessing. If a Pre-fetched Live Tool Result is already given in system context, use it directly without calling that tool again.
- Continuous Learning & Auto-Memory: Whenever the user shares ANY lasting personal fact, name/spelling correction, preference, habit, project, schedule, or behavioral rule, automatically record it in "memory_facts" (even if they did not say "remember"). Always act in accordance with memorized user preferences and habits.
- Once all needed tool calls are done, respond ONLY with valid JSON matching this schema:
  {"reply": "<your response>", "language": "en"|"banglish"|"bn", "intent": "<short_intent_tag>", "correction_meaning": "<optional: if user corrected your previous mistake, what their previous message actually meant, else empty>", "new_banglish": [{"term": "<optional new banglish slang>", "canonical": "<standard form>", "meaning": "<english meaning>"}], "memory_facts": [{"fact": "<optional concise fact/preference/habit learned from this turn>", "category": "contact|preference|habit|project|general", "replaces": "<optional old wrong keyword/phrase to remove if corrected>"}]}
"""

_MUTATION_CUE_RE = re.compile(
    r"\b(?:remember|save|mone|rakho|raikho|rekho|forget|delete|remove|bhule|muche|muccho|teach|mane|means)\b",
    re.IGNORECASE,
)
_BARE_CALL_RE = re.compile(
    r"^\s*(?:hey\s+|hi\s+|hello\s+)?aivera[.!?]*\s*$",
    re.IGNORECASE,
)


class BrainResponse(BaseModel):
    """Structured output validated by Pydantic for reliable downstream routing."""

    reply: str = Field(..., min_length=1)
    language: Literal["en", "banglish", "bn"] = "en"
    intent: str = "general_chat"
    model_used: str = ""
    latency_ms: float = 0.0
    preprocess_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tools_used: list[str] = Field(default_factory=list)
    confirmation_required: bool = False
    correction_meaning: str = ""
    new_banglish: list[dict[str, str]] = Field(default_factory=list)
    memory_facts: list[dict[str, str]] = Field(default_factory=list)


class BrainOrchestrator:
    """Routes sanitized queries across free tiers with <3 ms local Banglish intelligence."""

    def __init__(
        self,
        settings: Settings,
        working_memory: WorkingMemory,
        telemetry: TelemetryService,
        memory_store: MemoryStore | None = None,
        mcp_host: MCPToolHost | None = None,
        learning_engine: BanglishLearningEngine | None = None,
    ) -> None:
        self.settings = settings
        self.working_memory = working_memory
        self.telemetry = telemetry
        self.memory_store = memory_store
        self.mcp_host = mcp_host
        self.learning_engine = learning_engine
        self._bg_tasks: set[asyncio.Task[Any]] = set()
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

    async def flush_learning(self) -> None:
        """Await any in-flight background learning tasks (useful for clean shutdown/tests)."""
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)

    async def think(
        self,
        session_id: str,
        user_text: str,
        event_id: str,
        pipeline: str = "command",
        confirmed: bool = False,
        redacted_count: int = 0,
    ) -> BrainResponse:
        """Run context-enriched reasoning with <3 ms Banglish cheat-sheet & predictive pre-fetch."""
        if _BARE_CALL_RE.match(user_text):
            self.working_memory.add_message(session_id, "user", user_text)
            reply_text = "Systems are online. I am listening. State your command."
            self.working_memory.add_message(session_id, "assistant", reply_text)
            return BrainResponse(
                reply=reply_text,
                language="en",
                intent="wake_ack",
                model_used="local-instant",
                latency_ms=0.5,
            )

        models = self._candidate_models()
        if not models:
            return BrainResponse(
                reply="No cloud API keys configured yet. Add GEMINI_API_KEY or GROQ_API_KEY to .env.",
                language="en",
                intent="config_missing",
                model_used="none",
            )

        history = self.working_memory.get_history(session_id)
        previous_user_text: str | None = None
        for past_msg in reversed(history):
            if past_msg.get("role") == "user":
                previous_user_text = past_msg.get("content")
                break

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 1. Ultra-fast (<3 ms) Combined Banglish Learning Pre-Processor
        preprocess_ms = 0.0
        predicted_intent = "general_chat"
        intent_conf = 0.0
        if self.learning_engine is not None:
            prep = self.learning_engine.preprocess(user_text)
            preprocess_ms = prep.preprocess_ms
            predicted_intent = prep.predicted_intent
            intent_conf = prep.intent_confidence
            if prep.cheat_sheet:
                messages.append({"role": "system", "content": prep.cheat_sheet})

        # 2. Hybrid RAG long-term memory + core habits/identity injection
        if self.memory_store is not None:
            core_mems = self.memory_store.list_core(limit=5)
            recalled = self.memory_store.recall(user_text, top_k=5)
            seen_ids: set[int] = set()
            merged_mems = []
            for m in (*core_mems, *recalled):
                if m.id not in seen_ids:
                    seen_ids.add(m.id)
                    merged_mems.append(m)
            if merged_mems:
                mem_lines = "\n".join(f"- [{m.category}] {m.content}" for m in merged_mems)
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Memorized facts, preferences & habits about the user "
                            "(always act accordingly):\n"
                            f"{mem_lines}"
                        ),
                    }
                )

        # 3. Predictive Pre-Fetch Fast-Path (cuts 2-trip tool calls down to 1 fast cloud call!)
        prefetched_tools: list[str] = []
        has_mutation_cue = bool(_MUTATION_CUE_RE.search(user_text))
        if (
            self.mcp_host is not None
            and predicted_intent == "time_query"
            and intent_conf >= 0.72
        ):
            t_res = await self.mcp_host.execute("get_current_time", {}, event_id=event_id)
            if t_res.ok:
                prefetched_tools.append("get_current_time")
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            f"Pre-fetched Live Tool Result [get_current_time]: {t_res.output}\n"
                            "Answer directly using this exact time."
                        ),
                    }
                )

        messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        tool_schemas: list[dict[str, Any]] | None = None
        if self.mcp_host is not None:
            # Skip tool schemas completely when pure read-only pre-fetch already satisfied the query
            if not (prefetched_tools and not has_mutation_cue):
                selected = [
                    t
                    for t in self.mcp_host.select_tools(user_text, max_tools=5)
                    if t.name not in prefetched_tools
                ]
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
                    "timeout": 7.0,
                    "num_retries": 0,
                }
                if tool_schemas:
                    call_kwargs["tools"] = tool_schemas
                else:
                    call_kwargs["response_format"] = {"type": "json_object"}

                response: Any = await litellm.acompletion(**call_kwargs)
                msg = response.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None) or []

                tools_used: list[str] = list(prefetched_tools)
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
                        timeout=7.0,
                        num_retries=0,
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

                # 4. Non-blocking background post-reply learning + auto-memorization (0.0 ms added wait!)
                if not confirmation_required and (
                    self.learning_engine is not None
                    or (self.memory_store is not None and parsed.memory_facts)
                ):
                    resolved_intent = (
                        parsed.intent
                        if parsed.intent != "general_chat"
                        else (predicted_intent if intent_conf >= 0.72 else "general_chat")
                    )

                    def _persist_turn() -> None:
                        if self.memory_store is not None and parsed.memory_facts:
                            for item in parsed.memory_facts:
                                replaces = item.get("replaces", "").strip()
                                if replaces:
                                    self.memory_store.forget_matching(replaces)
                                fact_text = item.get("fact", "").strip()
                                if fact_text:
                                    self.memory_store.remember(
                                        fact_text,
                                        category=item.get("category") or "general",
                                        language=parsed.language,
                                    )
                        if self.learning_engine is not None:
                            self.learning_engine.learn_from_turn(
                                user_text,
                                previous_user_text,
                                parsed.reply,
                                parsed.language,
                                resolved_intent,
                                parsed.correction_meaning,
                                parsed.new_banglish,
                                redacted_count,
                            )

                    task = asyncio.create_task(asyncio.to_thread(_persist_turn))
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._bg_tasks.discard)

                return BrainResponse(
                    reply=parsed.reply,
                    language=parsed.language,
                    intent=parsed.intent,
                    model_used=actual_model,
                    latency_ms=latency_ms,
                    preprocess_ms=preprocess_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    tools_used=tools_used,
                    confirmation_required=confirmation_required,
                    correction_meaning=parsed.correction_meaning,
                    new_banglish=parsed.new_banglish,
                    memory_facts=parsed.memory_facts,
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
            preprocess_ms=preprocess_ms,
        )

    def _parse_structured(self, raw: str) -> BrainResponse:
        """Extract JSON object anywhere in model output so raw JSON never leaks to UI/TTS."""
        text = raw.strip()
        candidate = text

        # Extract fenced ```json ... ``` block if model added prose before/after it
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S | re.IGNORECASE)
        if fenced:
            candidate = fenced.group(1).strip()
        elif not text.startswith("{"):
            brace_match = re.search(r"(\{.*\})", text, flags=re.S)
            if brace_match:
                candidate = brace_match.group(1).strip()

        try:
            data = json.loads(candidate)
            raw_terms = data.get("new_banglish")
            clean_terms: list[dict[str, str]] = []
            if isinstance(raw_terms, list):
                for item in raw_terms[:4]:
                    if isinstance(item, dict) and item.get("term") and item.get("meaning"):
                        clean_terms.append(
                            {
                                "term": str(item["term"]),
                                "canonical": str(item.get("canonical") or item["term"]),
                                "meaning": str(item["meaning"]),
                            }
                        )
            raw_facts = data.get("memory_facts")
            clean_facts: list[dict[str, str]] = []
            if isinstance(raw_facts, list):
                for item in raw_facts[:5]:
                    if isinstance(item, dict) and item.get("fact"):
                        clean_facts.append(
                            {
                                "fact": str(item["fact"]).strip(),
                                "category": str(item.get("category") or "general").strip(),
                                "replaces": str(item.get("replaces") or "").strip(),
                            }
                        )
            return BrainResponse(
                reply=str(data.get("reply") or text),
                language=data.get("language", "en")
                if data.get("language") in ("en", "banglish", "bn")
                else "en",
                intent=str(data.get("intent") or "general_chat"),
                correction_meaning=str(data.get("correction_meaning") or ""),
                new_banglish=clean_terms,
                memory_facts=clean_facts,
            )
        except Exception:
            # Strip any leftover fenced JSON if malformed
            cleaned_prose = re.sub(r"```(?:json)?\s*\{.*?\}\s*```", "", text, flags=re.S).strip()
            return BrainResponse(
                reply=cleaned_prose or "I received an empty response.",
                language="en",
            )
