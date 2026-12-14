import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional

from Backend.Core.event_bus import JarvisEvent, JarvisEventBus
from Backend.Core.proactive_triage import WakeupSignal
from Backend.Core.state_store import JarvisStateStore
from Backend.Core.task_runner import CheckpointTaskRunner


class FastAlertAndStager:
    """Delivers immediate Layer 3 -> Layer 1 fast alerts and stages Layer 2 drafts/approvals."""

    def __init__(
        self,
        store: JarvisStateStore,
        bus: Optional[JarvisEventBus] = None,
        runner: Optional[CheckpointTaskRunner] = None,
        fast_deliver_fn: Optional[Callable[[str, str, Dict[str, Any]], bool]] = None,
    ):
        self.store = store
        self.bus = bus
        self.runner = runner
        self.fast_deliver_fn = fast_deliver_fn

    def trigger_fast_alert(
        self,
        signal: WakeupSignal,
        stage_tool: Optional[str] = None,
        stage_args: Optional[Dict[str, Any]] = None,
        risk_level: str = "write",
        ttl_seconds: int = 1800,
    ) -> Dict[str, Any]:
        alert_text = f"[FAST-ALERT:{signal.source}] {signal.summary}"
        delivered = False
        meta = {"source": signal.source, "session_id": signal.session_id, "fast_alert": True}

        if self.fast_deliver_fn:
            delivered = bool(self.fast_deliver_fn(signal.channel, alert_text, meta))

        if self.bus:
            self.bus.publish(
                JarvisEvent(
                    event_type="fast_alert",
                    channel=signal.channel,
                    session_id=signal.session_id,
                    payload={"summary": signal.summary, "delivered": delivered, "metadata": signal.metadata or {}},
                )
            )

        staged_approval_id: Optional[str] = None
        staged_task_id: Optional[str] = None

        if stage_tool:
            staged_approval_id = f"apr_{uuid.uuid4().hex[:12]}"
            expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat()
            
            self.store.create_approval_request(
                approval_id=staged_approval_id,
                operation_id=f"op_{uuid.uuid4().hex[:12]}",
                jarvis_user_id="default_user",
                channel=signal.channel,
                session_id=signal.session_id,
                tool_name=stage_tool,
                risk_level=risk_level,
                args=stage_args or {},
                expires_at=expires_at,
                idempotency_key=None,
            )

        if self.runner:
            staged_task_id = self.runner.enqueue(
                task_type="async_stage_draft",
                payload={
                    "source": signal.source,
                    "summary": signal.summary,
                    "approval_id": staged_approval_id,
                    "metadata": signal.metadata or {},
                },
            )

        return {
            "delivered": delivered,
            "staged_approval_id": staged_approval_id,
            "staged_task_id": staged_task_id,
        }

    def requeue_digest_approval(self, digest_id: str, ttl_seconds: int = 1800) -> Optional[str]:
        with self.store._connect() as conn:
            row = conn.execute(
                "SELECT metadata_json FROM digest_events WHERE digest_id = ?",
                (digest_id,),
            ).fetchone()
        if not row:
            return None
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except Exception:
            return None
            
        tool_name = meta.get("tool_name")
        if not tool_name:
            return None
        
        new_id = f"apr_{uuid.uuid4().hex[:12]}"
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat()
        
        self.store.create_approval_request(
            approval_id=new_id,
            operation_id=f"op_{uuid.uuid4().hex[:12]}",
            jarvis_user_id="default_user",
            channel=meta.get("channel", "default"),
            session_id=meta.get("session_id", "default"),
            tool_name=str(tool_name),
            risk_level=str(meta.get("risk_level") or "write"),
            args=meta.get("args") or {},
            expires_at=expires_at,
            idempotency_key=None,
        )
        return new_id