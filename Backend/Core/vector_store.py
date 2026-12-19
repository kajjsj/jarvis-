import sqlite3
import struct
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

def serialize_f32(vector: List[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *[float(x) for x in vector])

class VectorStore(ABC):
    @abstractmethod
    def upsert_chunk(self, chunk_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def should_upgrade_to_sqlite_vec(self) -> Dict[str, Any]:
        raise NotImplementedError

class Fts5ToSqliteVecStore(VectorStore):
    """SQLite FTS5 store with zero-hit/volume telemetry and real sqlite-vec upgrade/search."""
    ZERO_HIT_THRESHOLD = 0.15
    CHUNK_COUNT_THRESHOLD = 5000
    CORPUS_BYTES_THRESHOLD = 1_572_864  # 1.5 MB

    def __init__(
        self,
        db_path: str,
        vec_search_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        embedding_dim: int = 384,
    ):
        self.db_path = db_path
        self.vec_search_fn = vec_search_fn
        self.embed_fn = embed_fn
        self.embedding_dim = int(embedding_dim)
        self.use_sqlite_vec = False
        self._sqlite_vec_ready = False
        self._init_tables()

    def _connect(self, load_vec: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        if load_vec:
            try:
                import sqlite_vec  # type: ignore
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                self._sqlite_vec_ready = True
            except Exception:
                self._sqlite_vec_ready = False
        return conn

    def _table_columns(self, conn: sqlite3.Connection, table_name: str) -> set[str]:
        return {
            row[1] if not isinstance(row, sqlite3.Row) else row["name"]
            for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        }

    def _fts_text_column(self, conn: sqlite3.Connection) -> str:
        cols = [
            row[1] if not isinstance(row, sqlite3.Row) else row["name"]
            for row in conn.execute("PRAGMA table_info(memory_chunks_fts)").fetchall()
        ]
        if "content" in cols:
            return "content"
        if "text" in cols:
            return "text"
        # Fallback: pick first column that isn't chunk_id
        for c in cols:
            if c != "chunk_id":
                return c
        return "content"

    def _init_tables(self) -> None:
        with self._connect(load_vec=False) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL DEFAULT '',
                    byte_len INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cols = self._table_columns(conn, "memory_chunks")
            if "content" not in cols:
                conn.execute("ALTER TABLE memory_chunks ADD COLUMN content TEXT NOT NULL DEFAULT ''")
            if "byte_len" not in cols:
                conn.execute("ALTER TABLE memory_chunks ADD COLUMN byte_len INTEGER NOT NULL DEFAULT 0")
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_chunks_fts
                USING fts5(chunk_id UNINDEXED, content)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            telem_cols = self._table_columns(conn, "retrieval_telemetry")
            if "hit_count" not in telem_cols:
                conn.execute(
                    "ALTER TABLE retrieval_telemetry ADD COLUMN hit_count INTEGER NOT NULL DEFAULT 0"
                )

    def upgrade_to_sqlite_vec(self, backfill: bool = True) -> Dict[str, Any]:
        """Creates vec0 index, optionally backfills existing chunks, and enables vector search."""
        if not callable(self.embed_fn):
            return {"upgraded": False, "reason": "No embed_fn configured for sqlite-vec."}
        conn = self._connect(load_vec=True)
        try:
            if not self._sqlite_vec_ready:
                return {"upgraded": False, "reason": "sqlite-vec extension unavailable in Python sqlite3."}
            conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_chunks_vec
                USING vec0(chunk_id TEXT PRIMARY KEY, embedding float[{self.embedding_dim}])
                """
            )
            indexed = 0
            if backfill:
                rows = conn.execute("SELECT chunk_id, content FROM memory_chunks").fetchall()
                for row in rows:
                    vec = self.embed_fn(row["content"])
                    if len(vec) != self.embedding_dim:
                        continue
                    conn.execute(
                        "INSERT OR REPLACE INTO memory_chunks_vec(chunk_id, embedding) VALUES (?, ?)",
                        (row["chunk_id"], serialize_f32(vec)),
                    )
                    indexed += 1
            conn.commit()
            self.use_sqlite_vec = True
            return {"upgraded": True, "indexed_chunks": indexed, "dim": self.embedding_dim}
        finally:
            conn.close()

    def _upsert_vec_for_chunk(self, chunk_id: str, text: str) -> None:
        if not (self.use_sqlite_vec and callable(self.embed_fn)):
            return
        vec = self.embed_fn(text)
        if len(vec) != self.embedding_dim:
            return
        conn = self._connect(load_vec=True)
        try:
            if self._sqlite_vec_ready:
                conn.execute(
                    "INSERT OR REPLACE INTO memory_chunks_vec(chunk_id, embedding) VALUES (?, ?)",
                    (chunk_id, serialize_f32(vec)),
                )
                conn.commit()
        finally:
            conn.close()

    def _vector_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if callable(self.vec_search_fn):
            return self.vec_search_fn(query, top_k)
        if not callable(self.embed_fn):
            return []
        q_vec = self.embed_fn(query)
        if len(q_vec) != self.embedding_dim:
            return []
        conn = self._connect(load_vec=True)
        try:
            if not self._sqlite_vec_ready:
                return []
            rows = conn.execute(
                """
                SELECT v.chunk_id, m.content, v.distance
                FROM memory_chunks_vec v
                JOIN memory_chunks m ON m.chunk_id = v.chunk_id
                WHERE v.embedding MATCH ?
                ORDER BY v.distance
                LIMIT ?
                """,
                (serialize_f32(q_vec), int(top_k)),
            ).fetchall()
            return [
                {
                    "chunk_id": r["chunk_id"],
                    "content": r["content"],
                    "distance": float(r["distance"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def upsert_chunk(self, chunk_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        b_len = len(text.encode("utf-8"))
        with self._connect(load_vec=False) as conn:
            cols = self._table_columns(conn, "memory_chunks")
            has_text = "text" in cols
            has_content = "content" in cols
            has_bytes = "byte_len" in cols

            insert_cols = ["chunk_id"]
            insert_vals: list[Any] = [chunk_id]
            updates: list[str] = []

            if has_text:
                insert_cols.append("text")
                insert_vals.append(text)
                updates.append("text = excluded.text")
            if has_content:
                insert_cols.append("content")
                insert_vals.append(text)
                updates.append("content = excluded.content")
            if has_bytes:
                insert_cols.append("byte_len")
                insert_vals.append(b_len)
                updates.append("byte_len = excluded.byte_len")

            placeholders = ", ".join("?" for _ in insert_vals)
            col_sql = ", ".join(insert_cols)
            if updates:
                sql = (
                    f"INSERT INTO memory_chunks ({col_sql}) VALUES ({placeholders}) "
                    f"ON CONFLICT(chunk_id) DO UPDATE SET {', '.join(updates)}"
                )
            else:
                sql = f"INSERT OR REPLACE INTO memory_chunks ({col_sql}) VALUES ({placeholders})"

            conn.execute(sql, tuple(insert_vals))
            
            fts_col = self._fts_text_column(conn)
            conn.execute("DELETE FROM memory_chunks_fts WHERE chunk_id = ?", (chunk_id,))
            conn.execute(
                f"INSERT INTO memory_chunks_fts (chunk_id, {fts_col}) VALUES (?, ?)",
                (chunk_id, text),
            )
        if self.use_sqlite_vec:
            self._upsert_vec_for_chunk(chunk_id, text)

    def _record_telemetry(self, conn: sqlite3.Connection, query: str, hit_count: int) -> None:
        telem_cols = self._table_columns(conn, "retrieval_telemetry")
        cols = ["query"]
        vals: list[Any] = [query]
        if "hit_count" in telem_cols:
            cols.append("hit_count")
            vals.append(hit_count)
        if "hits" in telem_cols:
            cols.append("hits")
            vals.append(hit_count)
        placeholders = ", ".join("?" for _ in vals)
        conn.execute(
            f"INSERT INTO retrieval_telemetry ({', '.join(cols)}) VALUES ({placeholders})",
            tuple(vals),
        )

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.use_sqlite_vec:
            hits = self._vector_search(query, top_k)
            with self._connect(load_vec=False) as conn:
                self._record_telemetry(conn, query, len(hits))
            return hits
        safe_q = " OR ".join(
            tok for tok in "".join(c if c.isalnum() or c.isspace() else " " for c in query).split() if tok
        )
        hits: List[Dict[str, Any]] = []
        if safe_q:
            with self._connect(load_vec=False) as conn:
                fts_col = self._fts_text_column(conn)
                rows = conn.execute(
                    f"SELECT chunk_id, {fts_col} AS content FROM memory_chunks_fts WHERE memory_chunks_fts MATCH ? LIMIT ?",
                    (safe_q, top_k),
                ).fetchall()
                hits = [{"chunk_id": r["chunk_id"], "content": r["content"]} for r in rows]
        with self._connect(load_vec=False) as conn:
            self._record_telemetry(conn, query, len(hits))
        return hits

    def should_upgrade_to_sqlite_vec(self) -> Dict[str, Any]:
        with self._connect(load_vec=False) as conn:
            total_queries = conn.execute("SELECT COUNT(*) AS c FROM retrieval_telemetry").fetchone()["c"]
            zero_hits = conn.execute("SELECT COUNT(*) AS c FROM retrieval_telemetry WHERE hit_count = 0").fetchone()["c"]
            stats = conn.execute(
                "SELECT COUNT(*) AS n_chunks, COALESCE(SUM(byte_len), 0) AS total_bytes FROM memory_chunks"
            ).fetchone()
        zero_hit_rate = (zero_hits / total_queries) if total_queries > 0 else 0.0
        n_chunks = int(stats["n_chunks"])
        total_bytes = int(stats["total_bytes"])
        trigger_rate = total_queries >= 5 and zero_hit_rate > self.ZERO_HIT_THRESHOLD
        trigger_size = n_chunks >= self.CHUNK_COUNT_THRESHOLD or total_bytes >= self.CORPUS_BYTES_THRESHOLD
        upgrade = bool(trigger_rate or trigger_size)
        return {
            "upgrade_recommended": upgrade,
            "zero_hit_rate": round(zero_hit_rate, 4),
            "chunk_count": n_chunks,
            "corpus_bytes": total_bytes,
            "sqlite_vec_active": self.use_sqlite_vec,
            "reasons": [
                *(["zero_hit_rate_gt_15pct"] if trigger_rate else []),
                *(["corpus_volume_threshold"] if trigger_size else []),
            ],
        }