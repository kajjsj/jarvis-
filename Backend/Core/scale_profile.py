import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ScaleProfileConfig:
    postgres_dsn: Optional[str] = None
    redis_url: Optional[str] = None
    qdrant_url: Optional[str] = None
    qdrant_collection: str = "jarvis_memory"
    vector_dim: int = 384

    @classmethod
    def from_env(cls) -> "ScaleProfileConfig":
        return cls(
            postgres_dsn=(os.getenv("JARVIS_SCALE_PG_DSN") or os.getenv("DATABASE_URL") or "").strip() or None,
            redis_url=(os.getenv("JARVIS_SCALE_REDIS_URL") or os.getenv("REDIS_URL") or "").strip() or None,
            qdrant_url=(os.getenv("JARVIS_SCALE_QDRANT_URL") or os.getenv("QDRANT_URL") or "").strip() or None,
            qdrant_collection=(os.getenv("JARVIS_SCALE_QDRANT_COLLECTION") or "jarvis_memory").strip(),
            vector_dim=int(os.getenv("JARVIS_VECTOR_DIM") or "384"),
        )


class ScaleProfileStore:
    """Separate Scale backend wiring PostgreSQL (+pgvector), Redis, and Qdrant."""

    def __init__(self, config: Optional[ScaleProfileConfig] = None):
        self.config = config or ScaleProfileConfig.from_env()
        self._redis = None
        self._qdrant = None

    def status(self) -> Dict[str, Any]:
        return {
            "profile": "scale",
            "separate_from_lite": True,
            "postgres_configured": bool(self.config.postgres_dsn),
            "redis_configured": bool(self.config.redis_url),
            "qdrant_configured": bool(self.config.qdrant_url),
            "stores": ["PostgreSQL+pgvector", "Redis", "Qdrant"],
        }

    def cache_set(self, key: str, value: str, ttl_seconds: Optional[int] = None) -> bool:
        if not self.config.redis_url:
            return False
        try:
            import redis  # type: ignore

            if self._redis is None:
                self._redis = redis.Redis.from_url(self.config.redis_url, decode_responses=True)
            if ttl_seconds:
                self._redis.setex(key, int(ttl_seconds), value)
            else:
                self._redis.set(key, value)
            return True
        except Exception:
            return False

    def upsert_pgvector_chunk(self, chunk_id: str, content: str, embedding: List[float]) -> bool:
        if not self.config.postgres_dsn:
            return False
        try:
            import psycopg  # type: ignore

            with psycopg.connect(self.config.postgres_dsn) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS jarvis_scale_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        content TEXT NOT NULL,
                        embedding vector({self.config.vector_dim})
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO jarvis_scale_chunks (chunk_id, content, embedding)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE
                    SET content = EXCLUDED.content, embedding = EXCLUDED.embedding
                    """,
                    (chunk_id, content, embedding),
                )
            return True
        except Exception:
            return False

    def upsert_qdrant_point(
        self,
        point_id: Any,
        vector: List[float],
        payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if not self.config.qdrant_url:
            return False
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.models import Distance, PointStruct, VectorParams  # type: ignore

            if self._qdrant is None:
                self._qdrant = QdrantClient(url=self.config.qdrant_url)
            if not self._qdrant.collection_exists(self.config.qdrant_collection):
                self._qdrant.create_collection(
                    collection_name=self.config.qdrant_collection,
                    vectors_config=VectorParams(size=len(vector), distance=Distance.COSINE),
                )
            self._qdrant.upsert(
                collection_name=self.config.qdrant_collection,
                points=[PointStruct(id=point_id, vector=vector, payload=payload or {})],
            )
            return True
        except Exception:
            return False