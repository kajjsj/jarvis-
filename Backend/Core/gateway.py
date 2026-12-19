import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional
from Backend.Core.event_bus import JarvisEvent, JarvisEventBus
from Backend.Core.proactive_triage import ProactiveTriageEngine, WakeupSignal
from Backend.Core.state_store import JarvisStateStore
from Backend.Core.task_runner import CheckpointTaskRunner

APPROVE_WORDS = {"confirm", "approve", "yes", "y", "ok", "okay", "proceed"}
REJECT_WORDS = {"reject", "cancel", "deny", "no", "n", "abort"}

@dataclass
class IncomingMessage:
    channel: str                  #  "gui",  "voice",  "whatsapp",  "slack",  "discord",  "cli"
    text: str
    session_id: str = "default"
    sender: str = "user"
    modality: str = "text"        #  "text",  "voice",  "event"
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ToolSpec:
    name: str
    handler: Callable[[Dict[str, Any]], Any]
    risk_level: str = "read"      # "read" (reversible/low-risk), "write" (high-impact), or "privileged"
    description: str = ""
    allowed_keys: Optional[List[str]] = None
    required_keys: Optional[List[str]] = None

ChannelFormatter = Callable[[str, IncomingMessage], str]
ReasonerFn = Callable[[IncomingMessage, List[Dict[str, Any]], List[str]], Dict[str, Any]]


def extract_3d_payload(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        if value.get("ok") is False:
            return None
        payload = value.get("payload_3d")
        if isinstance(payload, dict):
            return payload
        result = value.get("result")
        if isinstance(result, dict) and ("model_path" in result or "actions" in result):
            return result
        if "model_path" in value or "actions" in value:
            return value
        return None
    payload = getattr(value, "payload_3d", None)
    return payload if isinstance(payload, dict) else None


class GatewayResponse(str):
    def __new__(cls, text: str, payload_3d: Optional[Dict[str, Any]] = None):
        obj = super().__new__(cls, text)
        obj.response = text
        obj.reply = text
        obj.payload_3d = payload_3d
        return obj


def default_channel_formatter(reply_text: str, msg: IncomingMessage) -> str:
    if msg.modality == "voice":
        cleaned = " ".join(reply_text.splitlines()).strip()
        return cleaned[:400] if len(cleaned) > 400 else cleaned
    return reply_text

class JarvisGateway:
    """Unifies channels, read/write guardrails, ReAct tool execution, and state logging."""
    def __init__(
        self,
        store: JarvisStateStore,
        bus: JarvisEventBus,
        runner: Optional[CheckpointTaskRunner] = None,
        triage: Optional[ProactiveTriageEngine] = None,
        reasoner: Optional[ReasonerFn] = None,
        max_steps: int = 4,
    ):
        self.store = store
        self.bus = bus
        self.runner = runner
        self.triage = triage
        self.reasoner = reasoner
        self.max_steps = max_steps
        self.tools: Dict[str, ToolSpec] = {}
        self.formatters: Dict[str, ChannelFormatter] = {}
        self.last_pending_write: Optional[Dict[str, Any]] = None
        self.default_approval_ttl_seconds: int = 300
        self.privileged_approval_ttl_seconds: int = 120
        self._active_channel: str = "system"
        self._active_session_id: str = "default"
        self._active_user_id: str = "default_user"

    def register_tool(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def register_formatter(self, channel: str, formatter: ChannelFormatter) -> None:
        self.formatters[channel] = formatter

    def pop_pending_approval_prompt(self) -> Optional[Dict[str, Any]]:
        pending = getattr(self, "last_pending_write", None)
        if not isinstance(pending, dict) or not pending.get("approval_id"):
            return None
        self.last_pending_write = None
        approval_id = str(pending["approval_id"])
        tool_name = str(pending.get("tool") or "write_tool")
        tool_args = pending.get("args") if isinstance(pending.get("args"), dict) else {}
        expires_at = str(pending.get("expires_at") or "")
        text = (
            f"Approval required ({tool_name}) [{approval_id}]:\n"
            f"Args: {tool_args}\n"
            f"Expires: {expires_at}"
        )
        return {
            "approval_id": approval_id,
            "tool": tool_name,
            "args": tool_args,
            "expires_at": expires_at,
            "text": text,
            "approve_callback": f"approve:{approval_id}",
            "reject_callback": f"reject:{approval_id}",
        }

    def _resolve_delegation_scope(self, msg: IncomingMessage) -> str:
        meta = msg.metadata or {}
        for key in ("scope_id", "thread_id", "channel_id", "chat_id"):
            value = meta.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
        if msg.sender and str(msg.sender).strip():
            return str(msg.sender).strip()
        return "*"

    def _active_delegation_rule(self, msg: IncomingMessage) -> Optional[Any]:
        finder = getattr(self.store, "find_active_delegated_reply_rule", None)
        if not callable(finder):
            return None
        scope_id = self._resolve_delegation_scope(msg)
        return finder(msg.channel, scope_id)

    def _resolve_user_id(self, channel: str, session_id: str, sender: str = "user") -> str:
        external_id = session_id or sender or "default"
        return self.store.resolve_identity(
            channel=channel,
            external_id=external_id,
            default_user_id="default_user",
            display_name=sender if sender != "user" else None,
        )

    def _compute_idempotency_key(
        self,
        user_id: str,
        tool_name: str,
        payload: Dict[str, Any],
        explicit_key: Optional[str],
    ) -> str:
        if explicit_key:
            return str(explicit_key)
        sanitized = {k: v for k, v in payload.items() if k != "confirmed"}
        digest = hashlib.sha256(
            json.dumps({"user": user_id, "tool": tool_name, "args": sanitized}, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:24]
        return f"{user_id}:{tool_name}:{digest}"

    def _is_mutating_risk(self, risk_level: str) -> bool:
        return risk_level in ("write", "privileged")

    def _is_action_approved(
        self,
        tool_name: str,
        risk_level: str,
        args: Dict[str, Any],
        *,
        internal_approved: bool = False,
    ) -> bool:
        if internal_approved:
            return True
        if risk_level == "privileged":
            return False
        auto_approve = self.store.get_preference("auto_approve_writes", False)
        if auto_approve is True:
            return True
        approved_tools = self.store.get_preference("approved_write_tools", [])
        return isinstance(approved_tools, list) and tool_name in approved_tools

    def _is_action_preapproved(self, tool_name: str, args: Dict[str, Any]) -> bool:
        spec = self.tools.get(tool_name)
        risk_level = spec.risk_level if spec else "unknown"
        return self._is_action_approved(tool_name, risk_level, args)

    def _validate_tool_args(self, spec: ToolSpec, payload: Dict[str, Any]) -> Optional[str]:
        if spec.required_keys:
            missing = [k for k in spec.required_keys if k not in payload or payload[k] in (None, "")]
            if missing:
                return f"Missing required arguments for '{spec.name}': {', '.join(missing)}"
        if spec.allowed_keys is not None:
            permitted = set(spec.allowed_keys) | {"confirmed"}
            extra = [k for k in payload.keys() if k not in permitted]
            if extra:
                return f"Disallowed arguments for '{spec.name}': {', '.join(extra)}"
        return None

    def _resolve_latest_pending_approval_id(self, session_id: Optional[str] = None) -> Optional[str]:
        """Resolve the most recent pending approval id, preferring the in-memory pointer
        and falling back to the state store when the pointer has been cleared."""
        if isinstance(self.last_pending_write, dict) and self.last_pending_write.get("approval_id"):
            return str(self.last_pending_write["approval_id"])
        getter = getattr(self.store, "list_pending_approvals", None) or getattr(
            self.store, "get_pending_approvals", None
        )
        if callable(getter):
            try:
                rows = getter(session_id=session_id) if session_id else getter()
            except Exception:
                rows = None
            if rows:
                first = rows[0] if isinstance(rows, list) else None
                if isinstance(first, dict) and first.get("approval_id"):
                    return str(first["approval_id"])
        return None

    def _extract_approval_command(self, text: str, session_id: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
        cleaned = (text or "").strip()
        lower = cleaned.lower()
        parts = cleaned.split()
        cmd = parts[0].lower() if parts else ""
        explicit_id = parts[1].strip() if len(parts) >= 2 else None

        if cmd in ("/approve", "approve") or lower in ("confirm", "yes", "y"):
            approval_id = explicit_id or self._resolve_latest_pending_approval_id(session_id)
            return "approve", approval_id

        if cmd in ("/reject", "reject") or lower in ("cancel", "deny", "no", "n"):
            approval_id = explicit_id or self._resolve_latest_pending_approval_id(session_id)
            return "reject", approval_id

        return None, None

    def invoke_tool(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        channel: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        internal_approved: bool = False,
    ) -> Dict[str, Any]:
        payload = dict(args or {})
        # --- SECURITY FIX: Strip untrusted "confirmed" from external args ---
        if not internal_approved:
            payload.pop("confirmed", None)
        # --------------------------------------------------------------------
        op_id = f"op_{uuid.uuid4().hex[:12]}"
        channel = channel or self._active_channel
        session_id = session_id or self._active_session_id
        user_id = user_id or self._active_user_id or self._resolve_user_id(channel, session_id)
        spec = self.tools.get(tool_name)
        if not spec:
            err_out = {"ok": False, "error": f"Unknown tool '{tool_name}'", "operation_id": op_id}
            self.store.record_operation_audit(
                operation_id=op_id,
                jarvis_user_id=user_id,
                channel=channel,
                session_id=session_id,
                tool_name=tool_name,
                risk_level="unknown",
                policy_decision="deny_unknown_tool",
                status="failed",
                args=payload,
                result=err_out,
            )
            return err_out
        idem_key = self._compute_idempotency_key(user_id, tool_name, payload, idempotency_key)
        validation_err = self._validate_tool_args(spec, payload)
        if validation_err:
            err_out = {"ok": False, "error": validation_err, "operation_id": op_id}
            self.store.record_operation_audit(
                operation_id=op_id,
                idempotency_key=idem_key,
                jarvis_user_id=user_id,
                channel=channel,
                session_id=session_id,
                tool_name=tool_name,
                risk_level=spec.risk_level,
                policy_decision="deny_invalid_args",
                status="failed",
                args=payload,
                result=err_out,
            )
            return err_out
        is_mutating = self._is_mutating_risk(spec.risk_level)
        if is_mutating:
            prior = self.store.get_completed_operation_by_key(idem_key)
            if prior and isinstance(prior.get("result"), dict) and prior["result"].get("ok"):
                replayed = dict(prior["result"])
                replayed["deduplicated"] = True
                replayed["operation_id"] = prior["operation_id"]
                self.store.record_operation_audit(
                    operation_id=op_id,
                    idempotency_key=idem_key,
                    jarvis_user_id=user_id,
                    channel=channel,
                    session_id=session_id,
                    tool_name=tool_name,
                    risk_level=spec.risk_level,
                    policy_decision="deduplicated_prior_completion",
                    status="completed",
                    args=payload,
                    result=replayed,
                )
                return replayed
        if spec.risk_level in ("write", "privileged") and not self._is_action_approved(
            tool_name,
            spec.risk_level,
            payload,
            internal_approved=internal_approved,
        ):
            ttl = (
                self.privileged_approval_ttl_seconds
                if spec.risk_level == "privileged"
                else self.default_approval_ttl_seconds
            )
            approval_id = f"apr_{uuid.uuid4().hex[:12]}"
            expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl)).isoformat()
            self.store.create_approval_request(
                approval_id=approval_id,
                operation_id=op_id,
                jarvis_user_id=user_id,
                channel=channel,
                session_id=session_id,
                tool_name=tool_name,
                risk_level=spec.risk_level,
                args=payload,
                expires_at=expires_at,
                idempotency_key=idem_key,
            )
            pending_payload = {
                "approval_id": approval_id,
                "operation_id": op_id,
                "tool": tool_name,
                "args": payload,
                "risk_level": spec.risk_level,
                "expires_at": expires_at,
                "message": f"Confirmation required before executing {spec.risk_level} action '{tool_name}'.",
            }
            self.last_pending_write = pending_payload
            self.store.record_operation_audit(
                operation_id=op_id,
                idempotency_key=idem_key,
                jarvis_user_id=user_id,
                channel=channel,
                session_id=session_id,
                tool_name=tool_name,
                risk_level=spec.risk_level,
                policy_decision="pending_approval",
                status="pending_approval",
                args=payload,
                result=pending_payload,
            )
            return {"ok": False, "confirmation_required": True, **pending_payload}
        try:
            result = spec.handler(payload)
            handler_failed = isinstance(result, dict) and result.get("ok") is False
            ok_out = {
                "ok": not handler_failed,
                "tool": tool_name,
                "result": result,
                "operation_id": op_id,
            }
            if handler_failed:
                ok_out["error"] = str(result.get("error") or "Tool execution failed")
            if is_mutating:
                # Only clear the pointer if it matches this specific operation
                if isinstance(self.last_pending_write, dict):
                    if self.last_pending_write.get("operation_id") == op_id:
                        self.last_pending_write = None
            self.store.record_operation_audit(
                operation_id=op_id,
                idempotency_key=idem_key,
                jarvis_user_id=user_id,
                channel=channel,
                session_id=session_id,
                tool_name=tool_name,
                risk_level=spec.risk_level,
                policy_decision="allowed_error" if handler_failed else "allowed",
                status="failed" if handler_failed else "completed",
                args=payload,
                result=ok_out,
            )
            return ok_out
        except Exception as exc:
            fail_out = {"ok": False, "tool": tool_name, "error": str(exc), "operation_id": op_id}
            self.store.record_operation_audit(
                operation_id=op_id,
                idempotency_key=idem_key,
                jarvis_user_id=user_id,
                channel=channel,
                session_id=session_id,
                tool_name=tool_name,
                risk_level=spec.risk_level,
                policy_decision="allowed_error",
                status="failed",
                args=payload,
                result=fail_out,
            )
            return fail_out

    def approve_pending_action(self, approval_id: str) -> Dict[str, Any]:
        res = self.store.resolve_approval_request(approval_id, "approve")
        if not res.get("ok"):
            return {"ok": False, "reason": res.get("reason", "invalid"), "error": f"Approval '{approval_id}' not approved."}
        req = res["request"]
        # --- SECURITY FIX: Do not inject "confirmed": True into args. ---
        # Rely entirely on internal_approved=True for authorization.
        if isinstance(self.last_pending_write, dict) and self.last_pending_write.get("approval_id") == approval_id:
            self.last_pending_write = None
        return self.invoke_tool(
            tool_name=req["tool_name"],
            args=dict(req.get("args") or {}),
            channel=req.get("channel") or "system",
            session_id=req.get("session_id") or "default",
            user_id=req.get("jarvis_user_id") or "default_user",
            idempotency_key=req.get("idempotency_key"),
            internal_approved=True,
        )
        # -----------------------------------------------------------------

    def reject_pending_action(self, approval_id: str) -> Dict[str, Any]:
        res = self.store.resolve_approval_request(approval_id, "reject")
        if not res.get("ok"):
            return {"ok": False, "reason": res.get("reason", "invalid"), "error": f"Approval '{approval_id}' not rejected."}
        req = res["request"]
        if isinstance(self.last_pending_write, dict) and self.last_pending_write.get("approval_id") == approval_id:
            self.last_pending_write = None
        return {"ok": True, "status": "rejected", "approval_id": approval_id, "tool": req["tool_name"]}

    def _default_reasoner(
        self,
        msg: IncomingMessage,
        history: List[Dict[str, Any]],
        observations: List[str],
    ) -> Dict[str, Any]:
        if not observations and "triage:" in msg.text.lower() and self.triage:
            summary = msg.text.split(":", 1)[1].strip() or "Incoming alert"
            return {
                "action": "tool",
                "tool": "triage_signal",
                "args": {"source": msg.channel, "summary": summary, "urgency": 0.8, "actionable": True},
            }
        if observations:
            return {"action": "respond", "text": f"Completed: {observations[-1]}"}
        return {"action": "respond", "text": f"[{msg.channel}] Received: {msg.text}"}

    def _consume_session_digest(self, session_id: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        if metadata.get("skip_digest"):
            return []
        seen_key = f"_digest_surfaced:{session_id}"
        if self.store.get_preference(seen_key):
            return []
        self.store.sweep_expired_approvals_to_digest()
        items = self.store.consume_unsurfaced_digest(limit=10)
        if items:
            self.store.set_preference(seen_key, True)
        return items

    def handle_message(self, msg: IncomingMessage, sync_gui_files: bool = False) -> str:
        from Backend.Core.turn_timing import TurnTimer

        timer = TurnTimer("turn", msg.session_id)
        self.bus.publish(
            JarvisEvent(
                event_type="user_message",
                channel=msg.channel,
                session_id=msg.session_id,
                payload={"text": msg.text, "metadata": {"sender": msg.sender, "modality": msg.modality, **(msg.metadata or {})}},
            )
        )
        digest_items = self._consume_session_digest(msg.session_id, msg.metadata or {})
        digest_prefix = ""
        if digest_items:
            summaries = "; ".join(
                str(item.get("summary") or "") for item in digest_items if item.get("summary")
            )
            if summaries:
                digest_prefix = f"Note (expired approvals): {summaries}\n\n"

        active_rule = self._active_delegation_rule(msg)
        msg_meta = dict(msg.metadata or {})
        msg_meta["delegated_reply_active"] = bool(active_rule is not None)
        if active_rule is not None:
            msg_meta["delegated_rule_id"] = getattr(active_rule, "rule_id", None)
            msg_meta["delegated_remaining_turns"] = max(
                0,
                int(getattr(active_rule, "max_turns", 0))
                - int(getattr(active_rule, "turns_used", 0)),
            )
        else:
            msg_meta.pop("delegated_rule_id", None)
            msg_meta.pop("delegated_remaining_turns", None)
        msg.metadata = msg_meta
        timer.mark("input_and_pre_route")

        raw_text = (msg.text or "").strip()
        payload_3d: Optional[Dict[str, Any]] = None
        approval_cmd, approval_id = self._extract_approval_command(msg.text, session_id=msg.session_id)
        if approval_cmd == "approve":
            if not approval_id:
                raw_reply = "No pending write action to approve."
            else:
                res = self.approve_pending_action(approval_id)
                payload_3d = extract_3d_payload(res) or payload_3d
                if res.get("ok"):
                    raw_reply = f"Approved and executed '{res.get('tool')}': {res.get('result')}"
                else:
                    raw_reply = res.get("error") or f"Could not approve '{approval_id}'."
        elif approval_cmd == "reject":
            if not approval_id:
                raw_reply = "No pending write action to reject."
            else:
                res = self.reject_pending_action(approval_id)
                if res.get("ok"):
                    raw_reply = f"Rejected pending action '{res.get('tool')}' ({approval_id})."
                else:
                    raw_reply = res.get("error") or f"Could not reject '{approval_id}'."
        elif raw_text.lower().startswith("triage:") and self.triage is not None:
            triage_prompt = raw_text.split(":", 1)[1].strip()
            if hasattr(self.triage, "handle_prompt"):
                raw_reply = str(self.triage.handle_prompt(triage_prompt, session_id=msg.session_id))
            elif hasattr(self.triage, "tick"):
                decisions = self.triage.tick()
                raw_reply = f"Triage tick completed ({len(decisions or [])} signal(s)): {decisions}"
            else:
                raw_reply = "Triage engine attached, but no prompt handler is available."
        else:
            history = self.store.get_recent_interactions(session_id=msg.session_id, limit=12)
            observations: List[str] = []
            raw_reply = ""
            active_reasoner = self.reasoner or self._default_reasoner
            prev_channel, prev_session, prev_user = (
                self._active_channel,
                self._active_session_id,
                self._active_user_id,
            )
            self._active_channel = msg.channel
            self._active_session_id = msg.session_id
            self._active_user_id = self._resolve_user_id(msg.channel, msg.session_id, msg.sender)
            try:
                for _ in range(self.max_steps):
                    reason_started = time.perf_counter()
                    decision = active_reasoner(msg, history, observations) or {}
                    payload_3d = extract_3d_payload(decision) or payload_3d
                    reason_elapsed = time.perf_counter() - reason_started
                    print(f"[TIMING] turn={msg.session_id} reasoner={reason_elapsed:.2f}s", flush=True)
                    action = decision.get("action", "respond")
                    if action == "tool":
                        tool_name = str(decision.get("tool", ""))
                        tool_args = decision.get("args") or {}
                        tool_started = time.perf_counter()
                        outcome = self.invoke_tool(tool_name, tool_args)
                        payload_3d = extract_3d_payload(outcome) or payload_3d
                        print(
                            f"[TIMING] turn={msg.session_id} tool:{tool_name}="
                            f"{time.perf_counter() - tool_started:.2f}s",
                            flush=True,
                        )
                        observations.append(f"{tool_name} -> {outcome}")
                        if outcome.get("confirmation_required"):
                            raw_reply = outcome["message"]
                            break
                    else:
                        raw_reply = str(decision.get("text", ""))
                        break
            finally:
                self._active_channel, self._active_session_id, self._active_user_id = (
                    prev_channel,
                    prev_session,
                    prev_user,
                )
            if not raw_reply:
                raw_reply = observations[-1] if observations else "No response generated."

        formatter = self.formatters.get(msg.channel, default_channel_formatter)
        formatted_reply = formatter(raw_reply, msg)
        if digest_prefix:
            formatted_reply = f"{digest_prefix}{formatted_reply}"
        self.bus.publish(
            JarvisEvent(
                event_type="assistant_message",
                channel=msg.channel,
                session_id=msg.session_id,
                payload={"text": formatted_reply, "metadata": {"modality": msg.modality}},
            )
        )
        if sync_gui_files:
            self.bus.sync_status_file("Ready", channel=msg.channel, session_id=msg.session_id)
            self.bus.sync_response_file(formatted_reply, channel=msg.channel, session_id=msg.session_id)
        if active_rule is not None:
            consumer = getattr(self.store, "consume_delegated_reply_turn", None)
            if callable(consumer):
                consumer(getattr(active_rule, "rule_id", ""))
        timer.mark("format_publish_and_sync")
        timer.finish()
        return GatewayResponse(formatted_reply, payload_3d)

    def enqueue_background_task(
        self,
        task_type: str,
        payload: Dict[str, Any],
        channel: str = "gui",
        session_id: str = "default",
    ) -> Optional[str]:
        if not self.runner:
            return None
        tid = self.runner.enqueue(
            task_type=task_type,
            payload=payload,
            channel=channel,
            session_id=session_id,
        )
        if self.triage:
            self.triage.decide(
                WakeupSignal(
                    source="task_runner",
                    summary=f"Queued background task {tid} ({task_type})",
                    urgency=0.3,
                    actionable=False,
                    channel=channel,
                    session_id=session_id,
                )
            )
        return tid
