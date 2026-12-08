"""Automated Nightly Memory Compactor (Figure 3, Step 6 — Zero-Bloat Scalability)."""

import time
from dataclasses import dataclass

from aivera.memory.database import LocalDatabase
from aivera.memory.store import HybridSQLiteMemoryStore


@dataclass(frozen=True)
class CompactionReport:
    """Summary of a single memory compaction & cache pruning pass."""

    pruned_cache_rows: int
    removed_duplicates: int
    remaining_memories: int
    latency_ms: float


class MemoryCompactor:
    """Deduplicates redundant memories, prunes expired cache, and optimizes SQLite."""

    def __init__(self, db: LocalDatabase, store: HybridSQLiteMemoryStore) -> None:
        self.db = db
        self.store = store

    def run(self) -> CompactionReport:
        """Execute a safe, zero-bloat compaction pass on local SSD storage."""
        t0 = time.perf_counter()

        # 1. Prune expired search_cache rows
        with self.db.connect() as conn:
            cur = conn.execute(
                "DELETE FROM search_cache WHERE datetime(expires_at) <= datetime('now')"
            )
            pruned_cache = int(cur.rowcount)

            rows = conn.execute(
                """
                SELECT id, content, category
                FROM memories
                ORDER BY id ASC
                """
            ).fetchall()

        # 2. Deduplicate normalized identical memories (keeping the earliest or latest? keep latest)
        seen: dict[tuple[str, str], int] = {}
        duplicate_ids: list[int] = []

        for row in rows:
            mid = int(row["id"])
            norm_text = " ".join(str(row["content"]).lower().split())
            cat = str(row["category"]).lower().strip()
            key = (cat, norm_text)
            if key in seen:
                # Remove the older duplicate and keep the newer one
                duplicate_ids.append(seen[key])
            seen[key] = mid

        removed = 0
        for dup_id in duplicate_ids:
            if self.store.forget(dup_id):
                removed += 1

        # 3. Optimize SQLite query planner statistics
        with self.db.connect() as conn:
            conn.execute("PRAGMA optimize;")
            remaining = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CompactionReport(
            pruned_cache_rows=pruned_cache,
            removed_duplicates=removed,
            remaining_memories=remaining,
            latency_ms=latency_ms,
        )

