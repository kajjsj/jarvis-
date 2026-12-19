import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from queue import Empty, Queue
from typing import Any, Callable, Dict, List, Optional

from Backend.Core.proactive_triage import ProactiveTriageEngine, WakeupSignal
from Backend.Core.state_store import JarvisStateStore


@dataclass
class CronJobSpec:
    name: str
    interval_seconds: float
    summary: str
    urgency: float = 0.5
    actionable: bool = False
    channel: str = "gui"
    session_id: str = "default"
    source: str = "cron"
    metadata: Dict[str, Any] = field(default_factory=dict)
    last_run_ts: float = 0.0


class Layer3TriggerHub:
    """Manages Cron, Heartbeat, and Webhook triggers and feeds ProactiveTriageEngine."""

    def __init__(
        self,
        store: JarvisStateStore,
        triage: ProactiveTriageEngine,
        heartbeat_interval_seconds: float = 60.0,
        heartbeat_fn: Optional[Callable[[JarvisStateStore, datetime], Optional[WakeupSignal]]] = None,
    ):
        self.store = store
        self.triage = triage
        self.heartbeat_interval_seconds = max(1.0, float(heartbeat_interval_seconds))
        self.heartbeat_fn = heartbeat_fn
        self._last_heartbeat_ts: float = 0.0
        self._cron_jobs: Dict[str, CronJobSpec] = {}
        self._webhook_queue: Queue[WakeupSignal] = Queue()

    def register_cron(self, job: CronJobSpec) -> None:
        self._cron_jobs[job.name] = job

    def push_webhook_event(
        self,
        summary: str,
        source: str = "webhook",
        urgency: float = 0.7,
        actionable: bool = False,
        channel: str = "gui",
        session_id: str = "default",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._webhook_queue.put(
            WakeupSignal(
                source=source,
                summary=summary,
                urgency=urgency,
                actionable=actionable,
                channel=channel,
                session_id=session_id,
                metadata=metadata or {},
            )
        )

    def evaluate(self, _store: JarvisStateStore, now: Optional[datetime] = None) -> List[WakeupSignal]:
        now_dt = now or datetime.now(timezone.utc)
        now_mono = time.monotonic()
        signals: List[WakeupSignal] = []

        # 1. Heartbeat check
        if (now_mono - self._last_heartbeat_ts) >= self.heartbeat_interval_seconds:
            self._last_heartbeat_ts = now_mono
            if callable(self.heartbeat_fn):
                hb_sig = self.heartbeat_fn(self.store, now_dt)
                if hb_sig is not None:
                    signals.append(hb_sig)
            else:
                signals.append(
                    WakeupSignal(
                        source="heartbeat",
                        summary="Runtime heartbeat ok",
                        urgency=0.1,
                        actionable=False,
                        channel="gui",
                        session_id="default",
                    )
                )

        # 2. Due cron jobs
        for job in self._cron_jobs.values():
            if (now_mono - job.last_run_ts) >= max(1.0, float(job.interval_seconds)):
                job.last_run_ts = now_mono
                signals.append(
                    WakeupSignal(
                        source=job.source,
                        summary=job.summary,
                        urgency=job.urgency,
                        actionable=job.actionable,
                        channel=job.channel,
                        session_id=job.session_id,
                        metadata=dict(job.metadata),
                    )
                )

        # 3. Drained webhook events
        while True:
            try:
                signals.append(self._webhook_queue.get_nowait())
            except Empty:
                break

        return signals

    def attach(self) -> None:
        self.triage.register_trigger(self.evaluate)