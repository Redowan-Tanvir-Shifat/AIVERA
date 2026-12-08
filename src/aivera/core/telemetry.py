"""Unit-economics telemetry and autonomy audit logging for A.I.V.E.R.A."""

from dataclasses import dataclass
from typing import Any

from aivera.core.autonomy import AutonomyLevel
from aivera.memory.database import LocalDatabase


@dataclass(frozen=True)
class TelemetryRecord:
    """Single inference or pipeline execution metric."""

    event_id: str
    pipeline: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    status: str = "ok"


class TelemetryService:
    """Persists latency, token usage, and audit trails in local SQLite WAL."""

    def __init__(self, db: LocalDatabase) -> None:
        self.db = db

    def log_inference(self, record: TelemetryRecord) -> None:
        """Record an LLM/pipeline execution event."""
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_logs (
                    event_id, pipeline, model, latency_ms,
                    prompt_tokens, completion_tokens, estimated_cost_usd, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.event_id,
                    record.pipeline,
                    record.model,
                    record.latency_ms,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.estimated_cost_usd,
                    record.status,
                ),
            )

    def log_audit(
        self,
        event_id: str,
        action_name: str,
        level: AutonomyLevel,
        confirmed: bool,
        summary: str,
    ) -> None:
        """Record an autonomy-gated action for security auditing."""
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    event_id, action_name, autonomy_level, confirmed, summary
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (event_id, action_name, int(level), int(confirmed), summary),
            )

    def get_summary(self) -> dict[str, Any]:
        """Return aggregate telemetry proof (grant & unit-economics ready)."""
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS total_estimated_cost_usd
                FROM telemetry_logs
                """
            ).fetchone()
            audit_row = conn.execute("SELECT COUNT(*) AS total_audits FROM audit_logs").fetchone()

        return {
            "total_calls": int(row["total_calls"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
            "total_prompt_tokens": int(row["total_prompt_tokens"]),
            "total_completion_tokens": int(row["total_completion_tokens"]),
            "total_estimated_cost_usd": round(float(row["total_estimated_cost_usd"]), 6),
            "total_audits": int(audit_row["total_audits"]),
        }

