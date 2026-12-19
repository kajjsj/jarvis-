import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from Backend.Core.state_store import JarvisStateStore

DeliverFn = Callable[[str, str, Dict[str, Any]], bool]


@dataclass
class NotificationPolicy:
    preferred_channel: str = "telegram"
    fallback_channels: Tuple[str, ...] = ("discord", "gui")
    dedup_window_seconds: float = 120.0
    allow_critical_during_quiet_hours: bool = True


class NotificationRouter:
    """Routes proactive alerts with deduplication, quiet-hours policy, and channel fallback."""

    def __init__(
        self,
        store: JarvisStateStore,
        policy: Optional[NotificationPolicy] = None,
        deliverers: Optional[Dict[str, DeliverFn]] = None,
    ):
        self.store = store
        self.policy = policy or NotificationPolicy()
        self.deliverers: Dict[str, DeliverFn] = dict(deliverers or {})
        self._recent_keys: Dict[str, float] = {}

    def register_deliverer(self, channel: str, fn: DeliverFn) -> None:
        self.deliverers[channel] = fn

    def is_quiet_hours(self, now: Optional[datetime] = None) -> bool:
        cfg = self.store.get_preference("quiet_hours")
        if not isinstance(cfg, dict):
            return False
        start_str = str(cfg.get("start", "")).strip()
        end_str = str(cfg.get("end", "")).strip()
        if not start_str or not end_str:
            return False
        try:
            sh, sm = [int(x) for x in start_str.split(":", 1)]
            eh, em = [int(x) for x in end_str.split(":", 1)]
            current = now or datetime.now(timezone.utc)
            cur_mins = current.hour * 60 + current.minute
            start_mins = sh * 60 + sm
            end_mins = eh * 60 + em
            if start_mins <= end_mins:
                return start_mins <= cur_mins < end_mins
            # Overnight window (e.g. 23:00 -> 07:00)
            return cur_mins >= start_mins or cur_mins < end_mins
        except Exception:
            return False

    def route(
        self,
        message: str,
        dedup_key: Optional[str] = None,
        critical: bool = False,
        target_channel: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        meta = dict(metadata or {})
        now_ts = time.monotonic()

        if dedup_key:
            last_ts = self._recent_keys.get(dedup_key)
            if last_ts is not None and (now_ts - last_ts) < self.policy.dedup_window_seconds:
                return {"ok": True, "status": "deduplicated", "dedup_key": dedup_key}
            self._recent_keys[dedup_key] = now_ts

        if self.is_quiet_hours() and not (critical and self.policy.allow_critical_during_quiet_hours):
            return {"ok": True, "status": "suppressed_quiet_hours"}

        ordered_channels: List[str] = []
        primary = target_channel or self.policy.preferred_channel
        if primary:
            ordered_channels.append(primary)
        for ch in self.policy.fallback_channels:
            if ch not in ordered_channels:
                ordered_channels.append(ch)

        for ch in ordered_channels:
            fn = self.deliverers.get(ch)
            if not fn:
                continue
            try:
                if fn(ch, message, meta):
                    return {"ok": True, "status": "delivered", "channel": ch}
            except Exception:
                continue

        return {"ok": False, "status": "undelivered", "attempted": ordered_channels}