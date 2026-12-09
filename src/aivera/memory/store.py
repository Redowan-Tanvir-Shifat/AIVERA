"""Repository-abstracted Hybrid 3-Tier MemoryStore (sqlite-vec + FTS5 RRF)."""

import re
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from aivera.memory.database import LocalDatabase
from aivera.memory.embeddings import Embedder


@dataclass(frozen=True)
class MemoryItem:
    """Single recalled or stored long-term memory entry."""

    id: int
    content: str
    category: str = "general"
    language: str = "en"
    importance: int = 1
    score: float = 0.0
    created_at: str = ""


class MemoryStore(ABC):
    """Clean repository interface allowing Stage 1 SQLite -> Stage 3 Postgres swap."""

    @abstractmethod
    def remember(
        self,
        content: str,
        category: str = "general",
        language: str = "en",
        importance: int = 1,
    ) -> MemoryItem:
        """Persist a distilled fact or preference."""

    @abstractmethod
    def recall(self, query: str, top_k: int = 5) -> list[MemoryItem]:
        """Retrieve top_k relevant memories via hybrid semantic + lexical search."""

    @abstractmethod
    def list_core(self, limit: int = 5) -> list[MemoryItem]:
        """Return core identity, habit, and preference memories to guide every turn."""

    @abstractmethod
    def forget(self, memory_id: int) -> bool:
        """Delete a memory by ID."""

    @abstractmethod
    def forget_matching(self, query: str) -> int:
        """Delete memories matching a query/phrase (e.g. 'Forget what I just said')."""

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        """Return memory store counts and health metrics."""


def _serialize_f32(vector: list[float]) -> bytes:
    """Pack float list into compact little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"<{len(vector)}f", *vector)


def _sanitize_fts_query(query: str) -> str:
    """Extract safe alphanumeric/Banglish tokens joined with OR for FTS5 MATCH."""
    tokens = re.findall(r"[0-9A-Za-z\u0980-\u09FF]+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:12])


class HybridSQLiteMemoryStore(MemoryStore):
    """SQLite WAL + sqlite-vec + FTS5 store fused via Reciprocal Rank Fusion (RRF)."""

    RRF_K = 60

    def __init__(self, db: LocalDatabase, embedder: Embedder) -> None:
        self.db = db
        self.embedder = embedder

    def remember(
        self,
        content: str,
        category: str = "general",
        language: str = "en",
        importance: int = 1,
    ) -> MemoryItem:
        clean = content.strip()
        with self.db.connect() as conn:
            existing = conn.execute(
                """
                SELECT id, content, category, language, importance, created_at
                FROM memories
                WHERE LOWER(content) = LOWER(?)
                LIMIT 1
                """,
                (clean,),
            ).fetchone()
            if existing is not None:
                return MemoryItem(
                    id=int(existing["id"]),
                    content=str(existing["content"]),
                    category=str(existing["category"]),
                    language=str(existing["language"]),
                    importance=int(existing["importance"]),
                    score=1.0,
                    created_at=str(existing["created_at"]),
                )

        vec = self.embedder.embed_passage(clean)
        vec_bytes = _serialize_f32(vec)

        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (content, category, language, importance)
                VALUES (?, ?, ?, ?)
                """,
                (clean, category, language, importance),
            )
            mem_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
                (mem_id, vec_bytes),
            )
            row = conn.execute(
                "SELECT id, content, category, language, importance, created_at FROM memories WHERE id = ?",
                (mem_id,),
            ).fetchone()

        return MemoryItem(
            id=int(row["id"]),
            content=str(row["content"]),
            category=str(row["category"]),
            language=str(row["language"]),
            importance=int(row["importance"]),
            created_at=str(row["created_at"]),
        )

    def recall(self, query: str, top_k: int = 5) -> list[MemoryItem]:
        clean_q = query.strip()
        if not clean_q:
            return []

        with self.db.connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            if total == 0:
                return []

        q_vec = self.embedder.embed_query(clean_q)
        q_bytes = _serialize_f32(q_vec)
        fts_expr = _sanitize_fts_query(clean_q)

        rrf_scores: dict[int, float] = {}
        fetch_limit = max(top_k * 3, 15)

        with self.db.connect() as conn:
            # 1. Semantic vector KNN search (sqlite-vec requires k = ? on vec0 KNN queries)
            vec_rows = conn.execute(
                """
                SELECT memory_id, distance
                FROM memories_vec
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (q_bytes, fetch_limit),
            ).fetchall()

            for rank, row in enumerate(vec_rows, start=1):
                mid = int(row["memory_id"])
                rrf_scores[mid] = rrf_scores.get(mid, 0.0) + (1.0 / (self.RRF_K + rank))

            # 2. Lexical BM25 search (SQLite FTS5) for exact Banglish/proper nouns
            if fts_expr:
                fts_rows = conn.execute(
                    """
                    SELECT rowid AS memory_id, bm25(memories_fts) AS rank_score
                    FROM memories_fts
                    WHERE memories_fts MATCH ?
                    ORDER BY rank_score
                    LIMIT ?
                    """,
                    (fts_expr, fetch_limit),
                ).fetchall()

                for rank, row in enumerate(fts_rows, start=1):
                    mid = int(row["memory_id"])
                    rrf_scores[mid] = rrf_scores.get(mid, 0.0) + (1.0 / (self.RRF_K + rank))

            if not rrf_scores:
                return []

            ranked_ids = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
            id_list = [mid for mid, _ in ranked_ids]
            placeholders = ",".join("?" for _ in id_list)
            rows = conn.execute(
                f"""
                SELECT id, content, category, language, importance, created_at
                FROM memories
                WHERE id IN ({placeholders})
                """,
                id_list,
            ).fetchall()

        by_id = {int(r["id"]): r for r in rows}
        results: list[MemoryItem] = []
        for mid, score in ranked_ids:
            r = by_id.get(mid)
            if r is None:
                continue
            results.append(
                MemoryItem(
                    id=mid,
                    content=str(r["content"]),
                    category=str(r["category"]),
                    language=str(r["language"]),
                    importance=int(r["importance"]),
                    score=round(score, 6),
                    created_at=str(r["created_at"]),
                )
            )
        return results

    def list_core(self, limit: int = 5) -> list[MemoryItem]:
        """Return core identity, habit, and preference memories to guide every turn."""
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, content, category, language, importance, created_at
                FROM memories
                WHERE category IN ('contact', 'habit', 'preference')
                ORDER BY importance DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            MemoryItem(
                id=int(r["id"]),
                content=str(r["content"]),
                category=str(r["category"]),
                language=str(r["language"]),
                importance=int(r["importance"]),
                score=1.0,
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def forget(self, memory_id: int) -> bool:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (memory_id,))
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    def forget_matching(self, query: str) -> int:
        matches = self.recall(query, top_k=1)
        if not matches:
            return 0
        return 1 if self.forget(matches[0].id) else 0

    def stats(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM memories").fetchone()
        return {"total_memories": int(row["total"])}

