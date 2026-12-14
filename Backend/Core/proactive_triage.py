from dataclasses import dataclass
from datetime import datetime, time
from typing import Any, Callable, Dict, List, Optional

from Backend.Core.event_bus import JarvisEvent, JarvisEventBus
from Backend.Core.state_store import JarvisStateStore


@dataclass
class WakeupSignal:
    source: str          # e.g., "calendar", "gmail", "slack", "cron", "task_runner"
    summary: str
    urgency: float = 0.5 # 0.0 (low) to 1.0 (critical)
    actionable: bool = False
    channel: str = "gui"
    session_id: str = "default"
    metadata: Optional[Dict[str, Any]] = None


TriggerEvaluator = Callable[[JarvisStateStore, datetime], List[WakeupSignal]]


def _parse_hhmm(val: str) -> Optional[time]:
    try:
        parts = val.strip().split(":")
        return time(int(parts[0]), int(parts[1]))
    except Exception:
        return None


def is_in_quiet_hours(store: JarvisStateStore, now_local: Optional[datetime] = None) -> bool:
    quiet = store.get_preference("quiet_hours")
    if not isinstance(quiet, dict):
        return False
    start = _parse_hhmm(str(quiet.get("start", "")))
    end = _parse_hhmm(str(quiet.get("end", "")))
    if not start or not end:
        return False

    current = (now_local or datetime.now().astimezone()).time()
    if start <= end:
        return start <= current <= end
    return current >= start or current <= end


class ProactiveTriageEngine:
    """Evaluates triggers and triages signals into silent, batch, or notify actions."""

    def __init__(
        self,
        store: JarvisStateStore,
        bus: Optional[JarvisEventBus] = None,
        notify_threshold: float = 0.75,
        batch_threshold: float = 0.4,
    ):
        self.store = store
        self.bus = bus
        self.notify_threshold = notify_threshold
        self.batch_threshold = batch_threshold
        self._evaluators: List[TriggerEvaluator] = []

    def register_trigger(self, evaluator: TriggerEvaluator) -> None:
        self._evaluators.append(evaluator)

    def decide(self, signal: WakeupSignal, now_local: Optional[datetime] = None) -> str:
        quiet = is_in_quiet_hours(self.store, now_local=now_local)
        score = max(0.0, min(1.0, float(signal.urgency) + (0.15 if signal.actionable else 0.0)))

        if quiet and score < 0.95:
            decision = "silent" if score < self.batch_threshold else "batch"
        else:
            if score >= self.notify_threshold:
                decision = "notify"
            elif score >= self.batch_threshold:
                decision = "batch"
            else:
                decision = "silent"

        self.store.record_pattern(
            pattern_type="triage_decision",
            pattern_key=f"{signal.source}:{decision}",
            data={"last_summary": signal.summary, "quiet_hours": quiet, "score": score},
            confidence_delta=0.05,
        )

        if self.bus:
            self.bus.publish(
                JarvisEvent(
                    event_type="proactive_triage",
                    channel=signal.channel,
                    session_id=signal.session_id,
                    payload={
                        "source": signal.source,
                        "summary": signal.summary,
                        "decision": decision,
                        "score": score,
                        "quiet_hours": quiet,
                        "metadata": signal.metadata or {},
                    },
                )
            )
        return decision

    def tick(self, now_local: Optional[datetime] = None) -> List[Dict[str, Any]]:
        now = now_local or datetime.now().astimezone()
        results: List[Dict[str, Any]] = []
        for evaluator in self._evaluators:
            signals = evaluator(self.store, now) or []
            for sig in signals:
                decision = self.decide(sig, now_local=now)
                results.append({"source": sig.source, "summary": sig.summary, "decision": decision})
        return results