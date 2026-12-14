import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from Backend.Core.vector_store import Fts5ToSqliteVecStore


@dataclass
class RetrievalEvalCase:
    query: str
    expected_chunk_ids: List[str]
    tags: List[str] = field(default_factory=list)


class ObservabilityAndRetrievalEvaluator:
    """Records execution trace spans in SQLite and runs retrieval eval suites."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_trace_table()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_trace_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_traces (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    layer TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def record_span(
        self,
        layer: str,
        operation: str,
        status: str = "ok",
        duration_ms: float = 0.0,
        payload: Optional[Dict[str, Any]] = None,
        trace_id: Optional[str] = None,
    ) -> str:
        span_id = f"spn_{uuid.uuid4().hex[:12]}"
        tid = trace_id or f"trc_{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_traces (span_id, trace_id, layer, operation, status, duration_ms, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span_id,
                    tid,
                    layer,
                    operation,
                    status,
                    float(duration_ms),
                    json.dumps(payload or {}, ensure_ascii=False),
                    time.time(),
                ),
            )
        return span_id

    def recent_traces(self, limit: int = 20, trace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if trace_id:
                rows = conn.execute(
                    "SELECT * FROM execution_traces WHERE trace_id = ? ORDER BY created_at DESC LIMIT ?",
                    (trace_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM execution_traces ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [
            {
                "span_id": r["span_id"],
                "trace_id": r["trace_id"],
                "layer": r["layer"],
                "operation": r["operation"],
                "status": r["status"],
                "duration_ms": r["duration_ms"],
                "payload": json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    def evaluate_retrieval(
        self,
        store: Fts5ToSqliteVecStore,
        cases: Sequence[RetrievalEvalCase],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        if not cases:
            return {"cases": 0, "hit_rate": 0.0, "precision_at_k": 0.0, "recall_at_k": 0.0}

        hits = 0
        precisions: List[float] = []
        recalls: List[float] = []
        per_case: List[Dict[str, Any]] = []

        for case in cases:
            t0 = time.perf_counter()
            results = store.search(case.query, top_k=top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            returned_ids = [str(item.get("chunk_id", "")) for item in results]
            expected_set = set(case.expected_chunk_ids)
            matched = [cid for cid in returned_ids if cid in expected_set]

            case_hit = 1.0 if matched else 0.0
            hits += int(bool(matched))
            prec = len(matched) / max(1, len(returned_ids))
            rec = len(matched) / max(1, len(expected_set)) if expected_set else 1.0

            precisions.append(prec)
            recalls.append(rec)
            per_case.append(
                {
                    "query": case.query,
                    "returned_ids": returned_ids,
                    "expected_ids": list(case.expected_chunk_ids),
                    "precision_at_k": round(prec, 4),
                    "recall_at_k": round(rec, 4),
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        summary = {
            "cases": len(cases),
            "top_k": top_k,
            "hit_rate": round(hits / len(cases), 4),
            "precision_at_k": round(sum(precisions) / len(precisions), 4),
            "recall_at_k": round(sum(recalls) / len(recalls), 4),
            "upgrade_check": store.should_upgrade_to_sqlite_vec(),
            "details": per_case,
        }
        self.record_span(
            layer="layer5",
            operation="retrieval_eval",
            status="ok",
            payload={k: v for k, v in summary.items() if k != "details"},
        )
        return summary