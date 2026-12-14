import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DELEGATED_REPLY_RULES_KEY = "delegated_reply_rules"

@dataclass
class DelegatedReplyRule:
    rule_id: str
    target_channel: str
    scope_id: str = "*"
    enabled: bool = False
    max_turns: int = 5
    turns_used: int = 0
    expires_at: Optional[str] = None
    allow_autonomous_chat: bool = False

    def is_active(self, now: Optional[datetime] = None) -> bool:
        if not self.enabled or not self.allow_autonomous_chat:
            return False
        if self.turns_used >= self.max_turns:
            return False
        if self.expires_at:
            exp = datetime.fromisoformat(self.expires_at)
            ref = now or datetime.now(timezone.utc)
            if ref >= exp:
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DelegatedReplyRule":
        return cls(
            rule_id=str(data["rule_id"]),
            target_channel=str(data["target_channel"]).strip().lower(),
            scope_id=str(data.get("scope_id", "*")).strip() or "*",
            enabled=bool(data.get("enabled", False)),
            max_turns=max(0, int(data.get("max_turns", 5))),
            turns_used=max(0, int(data.get("turns_used", 0))),
            expires_at=data.get("expires_at"),
            allow_autonomous_chat=bool(data.get("allow_autonomous_chat", False)),
        )

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

class JarvisStateStore:
    def __init__(self, db_path: str = "Data/jarvis_state.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS identities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    jarvis_user_id TEXT NOT NULL,
                    display_name TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(channel, external_id)
                );
                CREATE TABLE IF NOT EXISTS operation_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation_id TEXT NOT NULL UNIQUE,
                    idempotency_key TEXT,
                    jarvis_user_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    policy_decision TEXT NOT NULL,
                    status TEXT NOT NULL,
                    args_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approval_requests (
                    approval_id TEXT PRIMARY KEY,
                    operation_id TEXT NOT NULL,
                    idempotency_key TEXT,
                    jarvis_user_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    args_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    expires_at TEXT NOT NULL,
                    decided_at TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_tombstones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    reason TEXT,
                    deleted_at TEXT NOT NULL,
                    UNIQUE(scope, memory_key)
                );
                CREATE TABLE IF NOT EXISTS patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pattern_type TEXT NOT NULL,
                    pattern_key TEXT NOT NULL UNIQUE,
                    data_json TEXT NOT NULL DEFAULT '{}',
                    confidence REAL NOT NULL DEFAULT 0.5,
                    occurrences INTEGER NOT NULL DEFAULT 1,
                    last_seen TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS offline_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    outbox_id TEXT NOT NULL UNIQUE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    synced_at TEXT
                );
                CREATE TABLE IF NOT EXISTS digest_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    digest_id TEXT NOT NULL UNIQUE,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    surfaced INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    surfaced_at TEXT
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT 'gui',
                    session_id TEXT NOT NULL DEFAULT 'default',
                    status TEXT NOT NULL DEFAULT 'queued',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    checkpoint_json TEXT NOT NULL DEFAULT '{}',
                    error_text TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)

    def log_interaction(
        self,
        session_id: str,
        channel: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interactions (session_id, channel, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, channel, role, content, metadata_json, now),
            )

    def get_recent_interactions(
        self, session_id: str = "default", limit: int = 12
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT channel, role, content, metadata_json, created_at 
                FROM interactions 
                WHERE session_id = ? 
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        history = []
        for row in reversed(rows):
            item = {
                "channel": row["channel"],
                "role": row["role"],
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"]),
                "timestamp": row["created_at"],
            }
            history.append(item)
        return history

    def list_chat_sessions(self, limit: int = 30, query: str = "") -> list[dict[str, Any]]:
        q = (query or "").strip().lower()
        safe_limit = max(1, min(int(limit or 30), 200))
        sessions: dict[str, dict[str, Any]] = {}

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, channel, role, content, created_at
                FROM interactions
                ORDER BY created_at ASC, id ASC
                """
            ).fetchall()

        for row in rows:
            sid = str(row["session_id"] or "default").strip() or "default"
            role = str(row["role"] or "assistant").strip()
            content = str(row["content"] or "").strip()
            created_at = str(row["created_at"] or "")
            if not content:
                continue

            prefix = "You: " if role.lower() in ("user", "you") else "Jarvis: "
            line = f"{prefix}{content}"
            entry = sessions.setdefault(
                sid,
                {
                    "session_id": sid,
                    "title": "",
                    "lines": [],
                    "last_at": created_at,
                },
            )
            if not entry["title"] and role.lower() in ("user", "you"):
                entry["title"] = content[:52]
            entry["lines"].append(line)
            if created_at >= entry["last_at"]:
                entry["last_at"] = created_at

        results: list[dict[str, Any]] = []
        for sid, entry in sessions.items():
            lines = entry["lines"]
            if not lines:
                continue
            transcript = "\n".join(lines)
            if q and q not in transcript.lower() and q not in sid.lower():
                continue
            title = entry["title"] or lines[0].split(": ", 1)[-1][:52] or sid
            snippet = next((ln for ln in reversed(lines) if q and q in ln.lower()), lines[-1])
            results.append(
                {
                    "session_id": sid,
                    "title": title,
                    "snippet": snippet[:76],
                    "transcript": transcript,
                    "last_at": entry["last_at"],
                }
            )

        results.sort(key=lambda item: item.get("last_at") or "", reverse=True)
        return results[:safe_limit]

    def get_preference(self, key: str, default: Any = None) -> Any:
        if self.is_tombstoned("preference", key):
            return default
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM preferences WHERE key = ?", (key,)
            ).fetchone()
        if not row:
            return default
        raw = json.loads(row["value_json"])
        if isinstance(raw, dict) and "_value" in raw:
            return raw["_value"]
        return raw

    def set_preference(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        value_json = json.dumps(value, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value_json, updated_at) 
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET 
                    value_json = excluded.value_json, 
                    updated_at = excluded.updated_at
                """,
                (key, value_json, now),
            )

    def list_delegated_reply_rules(self) -> List[DelegatedReplyRule]:
        raw = self.get_preference(DELEGATED_REPLY_RULES_KEY, [])
        if not isinstance(raw, list):
            return []
        rules: List[DelegatedReplyRule] = []
        for item in raw:
            if isinstance(item, dict) and item.get("rule_id") and item.get("target_channel"):
                rules.append(DelegatedReplyRule.from_dict(item))
        return rules

    def upsert_delegated_reply_rule(
        self, rule: DelegatedReplyRule
    ) -> DelegatedReplyRule:
        normalized = DelegatedReplyRule.from_dict(rule.to_dict())
        rules = [
            existing
            for existing in self.list_delegated_reply_rules()
            if existing.rule_id != normalized.rule_id
        ]
        rules.append(normalized)
        self.set_preference(
            DELEGATED_REPLY_RULES_KEY, [existing.to_dict() for existing in rules]
        )
        return normalized

    def revoke_delegated_reply_rule(self, rule_id: str) -> bool:
        existing = self.list_delegated_reply_rules()
        remaining = [rule for rule in existing if rule.rule_id != rule_id]
        if len(remaining) == len(existing):
            return False
        self.set_preference(
            DELEGATED_REPLY_RULES_KEY, [rule.to_dict() for rule in remaining]
        )
        return True

    def find_active_delegated_reply_rule(
        self,
        target_channel: str,
        scope_id: str = "*",
        now: Optional[datetime] = None,
    ) -> Optional[DelegatedReplyRule]:
        channel = (target_channel or "").strip().lower()
        scope = (scope_id or "*").strip()
        rules = [
            rule
            for rule in self.list_delegated_reply_rules()
            if rule.target_channel == channel
        ]
        for candidate_scope in (scope, "*"):
            for rule in rules:
                if rule.scope_id == candidate_scope and rule.is_active(now=now):
                    return rule
        return None

    def consume_delegated_reply_turn(
        self,
        rule_id: str,
        now: Optional[datetime] = None,
    ) -> Optional[DelegatedReplyRule]:
        rules = self.list_delegated_reply_rules()
        updated_rule: Optional[DelegatedReplyRule] = None
        new_list: List[Dict[str, Any]] = []
        for rule in rules:
            if rule.rule_id == rule_id and rule.is_active(now=now):
                rule.turns_used += 1
                if rule.turns_used >= rule.max_turns:
                    rule.enabled = False
                updated_rule = rule
            new_list.append(rule.to_dict())
        if updated_rule is not None:
            self.set_preference(DELEGATED_REPLY_RULES_KEY, new_list)
        return updated_rule

    def resolve_identity(
        self,
        channel: str,
        external_id: str,
        default_user_id: str = "default_user",
        display_name: Optional[str] = None,
    ) -> str:
        clean_channel = (channel or "system").strip()
        clean_ext = str(external_id if external_id is not None else "default").strip() or "default"
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT jarvis_user_id FROM identities WHERE channel = ? AND external_id = ?",
                (clean_channel, clean_ext),
            ).fetchone()
            if row:
                if display_name:
                    conn.execute(
                        "UPDATE identities SET display_name = ?, updated_at = ? WHERE channel = ? AND external_id = ?",
                        (display_name, now, clean_channel, clean_ext),
                    )
                return str(row["jarvis_user_id"])
            conn.execute(
                """
                INSERT INTO identities (channel, external_id, jarvis_user_id, display_name, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean_channel, clean_ext, default_user_id, display_name, now, now),
            )
        return default_user_id

    def link_identity(
        self,
        channel: str,
        external_id: str,
        jarvis_user_id: str,
        display_name: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO identities (channel, external_id, jarvis_user_id, display_name, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel, external_id) DO UPDATE SET
                    jarvis_user_id = excluded.jarvis_user_id,
                    display_name = COALESCE(excluded.display_name, identities.display_name),
                    updated_at = excluded.updated_at
                """,
                (channel.strip(), str(external_id).strip(), jarvis_user_id.strip(), display_name, now, now),
            )

    def get_completed_operation_by_key(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        if not idempotency_key:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM operation_audit
                WHERE idempotency_key = ? AND status = 'completed'
                ORDER BY id DESC LIMIT 1
                """,
                (idempotency_key,),
            ).fetchone()
        if not row:
            return None
        return {
            "operation_id": row["operation_id"],
            "idempotency_key": row["idempotency_key"],
            "jarvis_user_id": row["jarvis_user_id"],
            "channel": row["channel"],
            "session_id": row["session_id"],
            "tool_name": row["tool_name"],
            "risk_level": row["risk_level"],
            "policy_decision": row["policy_decision"],
            "status": row["status"],
            "args": json.loads(row["args_json"]),
            "result": json.loads(row["result_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def record_operation_audit(
        self,
        operation_id: str,
        jarvis_user_id: str,
        channel: str,
        session_id: str,
        tool_name: str,
        risk_level: str,
        policy_decision: str,
        status: str,
        args: Optional[Dict[str, Any]] = None,
        result: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        encoded_args = json.dumps(args or {}, ensure_ascii=False)
        encoded_result = json.dumps(result or {}, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO operation_audit (
                    operation_id, idempotency_key, jarvis_user_id, channel, session_id,
                    tool_name, risk_level, policy_decision, status, args_json, result_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(operation_id) DO UPDATE SET
                    policy_decision = excluded.policy_decision,
                    status = excluded.status,
                    result_json = excluded.result_json,
                    updated_at = excluded.updated_at
                """,
                (
                    operation_id,
                    idempotency_key,
                    jarvis_user_id,
                    channel,
                    session_id,
                    tool_name,
                    risk_level,
                    policy_decision,
                    status,
                    encoded_args,
                    encoded_result,
                    now,
                    now,
                ),
            )

    def create_approval_request(
        self,
        approval_id: str,
        operation_id: str,
        jarvis_user_id: str,
        channel: str,
        session_id: str,
        tool_name: str,
        risk_level: str,
        args: Dict[str, Any],
        expires_at: str,
        idempotency_key: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approval_requests (
                    approval_id, operation_id, idempotency_key, jarvis_user_id,
                    channel, session_id, tool_name, risk_level, args_json,
                    status, expires_at, decided_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, NULL, ?)
                """,
                (
                    approval_id,
                    operation_id,
                    idempotency_key,
                    jarvis_user_id,
                    channel,
                    session_id,
                    tool_name,
                    risk_level,
                    json.dumps(args or {}, ensure_ascii=False),
                    expires_at,
                    now,
                ),
            )

    def get_approval_request(self, approval_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "approval_id": row["approval_id"],
            "operation_id": row["operation_id"],
            "idempotency_key": row["idempotency_key"],
            "jarvis_user_id": row["jarvis_user_id"],
            "channel": row["channel"],
            "session_id": row["session_id"],
            "tool_name": row["tool_name"],
            "risk_level": row["risk_level"],
            "args": json.loads(row["args_json"]),
            "status": row["status"],
            "expires_at": row["expires_at"],
            "decided_at": row["decided_at"],
            "created_at": row["created_at"],
        }

    def resolve_approval_request(self, approval_id: str, decision: str) -> Dict[str, Any]:
        normalized = (decision or "").strip().lower()
        if normalized not in ("approve", "approved", "reject", "rejected"):
            return {"ok": False, "reason": "invalid_decision"}
        target_status = "approved" if normalized in ("approve", "approved") else "rejected"
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if not row:
                conn.rollback()
                return {"ok": False, "reason": "not_found"}
            if row["status"] != "pending":
                conn.rollback()
                return {"ok": False, "reason": f"already_{row['status']}"}
            if row["expires_at"]:
                exp_raw = str(row["expires_at"]).replace("Z", "+00:00")
                exp_dt = datetime.fromisoformat(exp_raw)
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                if exp_dt <= now_dt:
                    conn.execute(
                        """
                        UPDATE approval_requests
                        SET status = 'expired', decided_at = ?
                        WHERE approval_id = ? AND status = 'pending'
                        """,
                        (now_iso, approval_id),
                    )
                    conn.commit()
                    return {"ok": False, "reason": "expired"}
            cur = conn.execute(
                """
                UPDATE approval_requests
                SET status = ?, decided_at = ?
                WHERE approval_id = ? AND status = 'pending'
                """,
                (target_status, now_iso, approval_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                return {"ok": False, "reason": "conflict"}
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()
        return {
            "ok": True,
            "status": target_status,
            "request": {
                "approval_id": row["approval_id"],
                "operation_id": row["operation_id"],
                "idempotency_key": row["idempotency_key"],
                "jarvis_user_id": row["jarvis_user_id"],
                "channel": row["channel"],
                "session_id": row["session_id"],
                "tool_name": row["tool_name"],
                "risk_level": row["risk_level"],
                "args": json.loads(row["args_json"] or "{}"),
            },
        }

    def expire_stale_approvals(self) -> List[Dict[str, Any]]:
        now_iso = utc_now_iso()
        now_dt = datetime.fromisoformat(now_iso)
        expired_items: List[Dict[str, Any]] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM approval_requests WHERE status = 'pending'"
            ).fetchall()
            for r in rows:
                if datetime.fromisoformat(r["expires_at"]) <= now_dt:
                    conn.execute(
                        "UPDATE approval_requests SET status = 'expired', decided_at = ? WHERE approval_id = ?",
                        (now_iso, r["approval_id"]),
                    )
                    expired_items.append(
                        {
                            "approval_id": r["approval_id"],
                            "operation_id": r["operation_id"],
                            "jarvis_user_id": r["jarvis_user_id"],
                            "channel": r["channel"],
                            "session_id": r["session_id"],
                            "tool_name": r["tool_name"],
                            "risk_level": r["risk_level"],
                            "expires_at": r["expires_at"],
                        }
                    )
        return expired_items

    def record_digest_event(
        self,
        digest_id: str,
        event_type: str,
        summary: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO digest_events (
                    digest_id, event_type, summary, metadata_json, surfaced, created_at, surfaced_at
                )
                VALUES (?, ?, ?, ?, 0, ?, NULL)
                """,
                (digest_id, event_type, summary, json.dumps(metadata or {}, ensure_ascii=False), now),
            )

    def sweep_expired_approvals_to_digest(self) -> List[Dict[str, Any]]:
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        swept: List[Dict[str, Any]] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM approval_requests WHERE status = 'pending' AND expires_at IS NOT NULL"
            ).fetchall()
            for r in rows:
                try:
                    exp_dt = datetime.fromisoformat(str(r["expires_at"]).replace("Z", "+00:00"))
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                except Exception:
                    continue
                if exp_dt <= now_dt:
                    conn.execute(
                        "UPDATE approval_requests SET status = 'expired', decided_at = ? WHERE approval_id = ?",
                        (now_iso, r["approval_id"]),
                    )
                    digest_id = f"dig_{r['approval_id']}"
                    meta = {
                        "approval_id": r["approval_id"],
                        "tool_name": r["tool_name"],
                        "risk_level": r["risk_level"],
                        "args": json.loads(r["args_json"] or "{}"),
                    }
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO digest_events (
                            digest_id, event_type, summary, metadata_json, surfaced, created_at, surfaced_at
                        )
                        VALUES (?, 'expired_approval', ?, ?, 0, ?, NULL)
                        """,
                        (
                            digest_id,
                            f"Expired pending action '{r['tool_name']}' ({r['approval_id']})",
                            json.dumps(meta, ensure_ascii=False),
                            now_iso,
                        ),
                    )
                    swept.append({"digest_id": digest_id, "summary": f"Expired pending action '{r['tool_name']}'", "metadata": meta})
        return swept

    def consume_unsurfaced_digest(self, limit: int = 20) -> List[Dict[str, Any]]:
        now = utc_now_iso()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM digest_events
                WHERE surfaced = 0
                ORDER BY id ASC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            ids = [r["id"] for r in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"UPDATE digest_events SET surfaced = 1, surfaced_at = ? WHERE id IN ({placeholders})",
                    [now, *ids],
                )
        return [
            {
                "id": r["id"],
                "digest_id": r["digest_id"],
                "event_type": r["event_type"],
                "summary": r["summary"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def set_preference_with_provenance(
        self,
        key: str,
        value: Any,
        source_kind: str = "explicit_user",
        source_ref: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM memory_tombstones WHERE scope = 'preference' AND memory_key = ?",
                (key,),
            )
        existing = self.get_preference_record(key)
        meta = existing.get("meta", {}) if existing else {}
        meta["provenance"] = {
            "source_kind": source_kind,
            "source_ref": source_ref,
            "updated_at": now,
        }
        payload = {"_value": value, "_meta": meta}
        encoded = json.dumps(payload, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, encoded, now),
            )

    def get_preference_record(self, key: str) -> Optional[Dict[str, Any]]:
        if self.is_tombstoned("preference", key):
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json, updated_at FROM preferences WHERE key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        raw = json.loads(row["value_json"])
        if isinstance(raw, dict) and "_value" in raw:
            return {
                "key": key,
                "value": raw["_value"],
                "meta": raw.get("_meta", {}),
                "updated_at": row["updated_at"],
            }
        return {
            "key": key,
            "value": raw,
            "meta": {"provenance": {"source_kind": "legacy_local"}},
            "updated_at": row["updated_at"],
        }

    def delete_preference_with_tombstone(
        self,
        key: str,
        reason: str = "user_deleted",
    ) -> bool:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM preferences WHERE key = ?", (key,))
            conn.execute(
                """
                INSERT INTO memory_tombstones (scope, memory_key, reason, deleted_at)
                VALUES ('preference', ?, ?, ?)
                ON CONFLICT(scope, memory_key) DO UPDATE SET
                    reason = excluded.reason,
                    deleted_at = excluded.deleted_at
                """,
                (key, reason, now),
            )
        return cur.rowcount > 0

    def is_tombstoned(self, scope: str, memory_key: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM memory_tombstones WHERE scope = ? AND memory_key = ?",
                (scope, memory_key),
            ).fetchone()
        return row is not None

    def get_tombstones(self, scope: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if scope:
                rows = conn.execute(
                    "SELECT * FROM memory_tombstones WHERE scope = ? ORDER BY id DESC",
                    (scope,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memory_tombstones ORDER BY id DESC"
                ).fetchall()
        return [
            {
                "id": r["id"],
                "scope": r["scope"],
                "memory_key": r["memory_key"],
                "reason": r["reason"],
                "deleted_at": r["deleted_at"],
            }
            for r in rows
        ]

    def record_pattern(
        self,
        pattern_type: str,
        pattern_key: str,
        data: Dict[str, Any],
        confidence_delta: float = 0.1,
        source_kind: str = "inferred",
    ) -> None:
        now = utc_now_iso()
        enriched = dict(data or {})
        enriched.setdefault("source_kind", source_kind)
        encoded = json.dumps(enriched, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM memory_tombstones WHERE scope = 'pattern' AND memory_key = ?",
                (pattern_key,),
            )
            existing = conn.execute(
                "SELECT confidence, occurrences FROM patterns WHERE pattern_key = ?",
                (pattern_key,),
            ).fetchone()
            if existing:
                new_conf = min(1.0, max(0.0, float(existing["confidence"]) + confidence_delta))
                new_occ = int(existing["occurrences"]) + 1
                conn.execute(
                    """
                    UPDATE patterns
                    SET pattern_type = ?, data_json = ?, confidence = ?, occurrences = ?, last_seen = ?
                    WHERE pattern_key = ?
                    """,
                    (pattern_type, encoded, new_conf, new_occ, now, pattern_key),
                )
            else:
                init_conf = min(1.0, max(0.1, 0.5 + confidence_delta))
                conn.execute(
                    """
                    INSERT INTO patterns (pattern_type, pattern_key, data_json, confidence, occurrences, last_seen)
                    VALUES (?, ?, ?, ?, 1, ?)
                    """,
                    (pattern_type, pattern_key, encoded, init_conf, now),
                )

    def get_patterns(
        self,
        pattern_type: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        query = (
            "SELECT id, pattern_type, pattern_key, data_json, confidence, occurrences, last_seen "
            "FROM patterns WHERE confidence >= ?"
        )
        params: List[Any] = [float(min_confidence)]
        if pattern_type:
            query += " AND pattern_type = ?"
            params.append(pattern_type)
        query += " ORDER BY last_seen DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            tombstoned_keys = {
                r["memory_key"]
                for r in conn.execute(
                    "SELECT memory_key FROM memory_tombstones WHERE scope = 'pattern'"
                ).fetchall()
            }
        return [
            {
                "id": r["id"],
                "pattern_type": r["pattern_type"],
                "pattern_key": r["pattern_key"],
                "data": json.loads(r["data_json"]),
                "confidence": r["confidence"],
                "occurrences": r["occurrences"],
                "last_seen": r["last_seen"],
            }
            for r in rows
            if r["pattern_key"] not in tombstoned_keys
        ]

    def delete_pattern_with_tombstone(
        self,
        pattern_key: str,
        reason: str = "user_deleted",
    ) -> bool:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM patterns WHERE pattern_key = ?", (pattern_key,))
            conn.execute(
                """
                INSERT INTO memory_tombstones (scope, memory_key, reason, deleted_at)
                VALUES ('pattern', ?, ?, ?)
                ON CONFLICT(scope, memory_key) DO UPDATE SET
                    reason = excluded.reason,
                    deleted_at = excluded.deleted_at
                """,
                (pattern_key, reason, now),
            )
        return cur.rowcount > 0

    def append_outbox_event(
        self,
        outbox_id: str,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO offline_outbox (
                    outbox_id, event_type, payload_json, status, created_at, synced_at
                )
                VALUES (?, ?, ?, 'pending', ?, NULL)
                """,
                (outbox_id, event_type, json.dumps(payload or {}, ensure_ascii=False), now),
            )

    def get_pending_outbox_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM offline_outbox
                WHERE status = 'pending'
                ORDER BY id ASC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "outbox_id": r["outbox_id"],
                "event_type": r["event_type"],
                "payload": json.loads(r["payload_json"]),
                "status": r["status"],
                "created_at": r["created_at"],
                "synced_at": r["synced_at"],
            }
            for r in rows
        ]

    def mark_outbox_synced(self, outbox_id: str) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE offline_outbox
                SET status = 'synced', synced_at = ?
                WHERE outbox_id = ?
                """,
                (now, outbox_id),
            )

    def create_task(
        self,
        task_id: str,
        task_type: str,
        channel: str = "gui",
        session_id: str = "default",
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, task_type, channel, session_id, status, payload_json,
                    checkpoint_json, error_text, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 'queued', ?, '{}', NULL, ?, ?)
                """,
                (
                    task_id,
                    task_type,
                    channel,
                    session_id,
                    json.dumps(payload or {}, ensure_ascii=False),
                    now,
                    now,
                ),
            )

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "task_id": row["task_id"],
            "task_type": row["task_type"],
            "channel": row["channel"],
            "session_id": row["session_id"],
            "status": row["status"],
            "payload": json.loads(row["payload_json"] or "{}"),
            "checkpoint": json.loads(row["checkpoint_json"] or "{}"),
            "error_text": row["error_text"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def claim_task(self, task_id: str) -> bool:
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = 'running', updated_at = ?
                WHERE task_id = ? AND status = 'queued'
                """,
                (now_iso, task_id),
            )
            conn.commit()
            return cur.rowcount == 1
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def update_task_checkpoint(
        self,
        task_id: str,
        checkpoint: Optional[Dict[str, Any]] = None,
        status: Optional[str] = None,
        error_text: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            updates = ["updated_at = ?"]
            params: List[Any] = [now]
            if checkpoint is not None:
                updates.append("checkpoint_json = ?")
                params.append(json.dumps(checkpoint, ensure_ascii=False))
            if status is not None:
                updates.append("status = ?")
                params.append(status)
            if error_text is not None:
                updates.append("error_text = ?")
                params.append(error_text)
            params.append(task_id)
            conn.execute(
                f"UPDATE tasks SET {', '.join(updates)} WHERE task_id = ?",
                params,
            )