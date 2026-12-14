import json
import os
import ssl
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple
from Backend.Core.state_store import JarvisStateStore

SECRET_KEY_MARKERS = ("token", "secret", "password", "api_key", "apikey", "private_key", "auth")
HEAVY_PAYLOAD_KEYS = ("content", "raw_text", "artifact_bytes", "mesh", "binary")

def _sanitize_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in payload.items():
            kl = str(k).lower()
            if any(m in kl for m in SECRET_KEY_MARKERS):
                continue
            if kl in HEAVY_PAYLOAD_KEYS and isinstance(v, str) and len(v) > 2048:
                cleaned[k] = f"<omitted_large_text:{len(v)}_chars>"
                continue
            cleaned[k] = _sanitize_payload(v)
        return cleaned
    if isinstance(payload, list):
        return [_sanitize_payload(item) for item in payload[:100]]
    return payload

class SupabaseOutboxSync:
    """Headless sync worker for compact outbox events and deletion tombstones."""
    def __init__(
        self,
        store: JarvisStateStore,
        supabase_url: Optional[str] = None,
        supabase_key: Optional[str] = None,
        batch_size: int = 25,
        timeout: float = 15.0,
    ):
        self.store = store
        self.supabase_url = (supabase_url or os.getenv("SUPABASE_URL") or "").strip().rstrip("/")
        self.supabase_key = (
            supabase_key
            or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
            or os.getenv("SUPABASE_ANON_KEY")
            or ""
        ).strip()
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        # Use certifi for reliable SSL certificate verification, falling back to default if unavailable
        try:
            import certifi
            self._ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            self._ssl_ctx = ssl.create_default_context()

    def is_configured(self) -> bool:
        return bool(self.supabase_url and self.supabase_key)

    def _post_upsert(self, table: str, rows: List[Dict[str, Any]], on_conflict: str) -> bool:
        if not rows:
            return True
        if not self.is_configured():
            return False
        url = f"{self.supabase_url}/rest/v1/{table}?on_conflict={on_conflict}"
        body = json.dumps(rows, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "apikey": self.supabase_key,
                "Authorization": f"Bearer {self.supabase_key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self._ssl_ctx) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, TimeoutError, ssl.SSLError, OSError):
            return False

    def sync_once(self) -> Dict[str, Any]:
        tombstones = self.store.get_tombstones()
        tombstone_pairs: Set[Tuple[str, str]] = {
            (str(t["scope"]), str(t["memory_key"])) for t in tombstones
        }
        tombstone_rows = [
            {
                "scope": t["scope"],
                "memory_key": t["memory_key"],
                "reason": t.get("reason"),
                "deleted_at": t["deleted_at"],
            }
            for t in tombstones[: self.batch_size]
        ]
        tombstones_ok = (
            self._post_upsert(
                "jarvis_memory_tombstones",
                tombstone_rows,
                on_conflict="scope,memory_key",
            )
            if tombstone_rows
            else True
        )
        pending = self.store.get_pending_outbox_events(limit=self.batch_size)
        if not pending:
            return {
                "ok": tombstones_ok,
                "pushed": 0,
                "tombstones_synced": len(tombstone_rows) if tombstones_ok else 0,
                "remaining": 0,
            }
        event_rows: List[Dict[str, Any]] = []
        skipped_ids: List[str] = []
        candidate_ids: List[str] = []
        for ev in pending:
            payload = _sanitize_payload(ev.get("payload") or {})
            t_scope = payload.get("tombstone_scope") or payload.get("scope")
            t_key = payload.get("tombstone_key") or payload.get("key") or payload.get("pattern_key")
            if t_scope and t_key and (str(t_scope), str(t_key)) in tombstone_pairs:
                skipped_ids.append(ev["outbox_id"])
                continue
            candidate_ids.append(ev["outbox_id"])
            event_rows.append(
                {
                    "outbox_id": ev["outbox_id"],
                    "event_type": ev["event_type"],
                    "payload": payload,
                    "source_kind": payload.get("source_kind", "local_outbox"),
                    "created_at": ev["created_at"],
                }
            )
        pushed_ok = (
            self._post_upsert(
                "jarvis_outbox_events",
                event_rows,
                on_conflict="outbox_id",
            )
            if event_rows
            else True
        )
        for oid in skipped_ids:
            self.store.mark_outbox_synced(oid)
        if pushed_ok:
            for oid in candidate_ids:
                self.store.mark_outbox_synced(oid)
        remaining = len(self.store.get_pending_outbox_events(limit=self.batch_size))
        return {
            "ok": bool(tombstones_ok and pushed_ok),
            "pushed": len(candidate_ids) if pushed_ok else 0,
            "skipped_tombstoned": len(skipped_ids),
            "remaining": remaining,
        }