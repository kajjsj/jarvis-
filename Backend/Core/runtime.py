import os
import threading
from typing import Any, Dict, Optional

from Backend.Core.event_bus import JarvisEvent, JarvisEventBus
from Backend.Core.gateway import IncomingMessage, JarvisGateway
from Backend.Core.notification_router import NotificationPolicy, NotificationRouter
from Backend.Core.proactive_triage import ProactiveTriageEngine
from Backend.Core.sqlite_backup import PeriodicSqliteBackupRunner
from Backend.Core.state_store import JarvisStateStore
from Backend.Core.task_runner import CheckpointTaskRunner
from Backend.Core.triggers import Layer3TriggerHub


class JarvisRuntime:
    """Central runtime wiring store, event bus, task runner, triage, gateway, and backups."""

    voice_bridge: Any = None

    def __init__(
        self,
        db_path: Optional[str] = None,
        files_dir: Optional[str] = None,
        triage_interval: float = 15.0,
        backup_interval: float = 900.0,
        backup_keep_last: int = 10,
        llm_router: Optional[Any] = None,
    ):
        self.llm_router = llm_router
        self.store = JarvisStateStore(
            db_path=db_path or os.path.join(os.getcwd(), "Data", "jarvis_v6.db")
        )
        self.bus = JarvisEventBus(
            store=self.store,
            files_dir=files_dir or os.path.join(os.getcwd(), "Frontend", "Files"),
        )
        self.runner = CheckpointTaskRunner(store=self.store)
        self.triage = ProactiveTriageEngine(store=self.store, bus=self.bus)
        self.trigger_hub = Layer3TriggerHub(store=self.store, triage=self.triage)
        self.trigger_hub.attach()
        self.gateway = JarvisGateway(
            store=self.store,
            bus=self.bus,
            runner=self.runner,
            triage=self.triage,
        )
        self.backup_runner = PeriodicSqliteBackupRunner(
            db_path=self.store.db_path,
            interval_seconds=backup_interval,
            keep_last=backup_keep_last,
        )
        self.triage_interval = triage_interval
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._triage_thread: Optional[threading.Thread] = None
        self.whatsapp_server: Optional[Any] = None
        self.langgraph_runner: Optional[Any] = None
        self.connector_hub: Optional[Any] = None
        self.observability: Optional[Any] = None
        self.vector_store: Optional[Any] = None

        self.notifier = NotificationRouter(
            store=self.store,
            policy=NotificationPolicy(preferred_channel="telegram", fallback_channels=("discord", "gui")),
        )
        self.notifier.register_deliverer(
            "gui",
            lambda _ch, msg, meta: (
                self.bus.sync_status_file("Alert", channel="gui", session_id=str(meta.get("session_id") or "default")),
                self.bus.sync_response_file(msg, channel="gui", session_id=str(meta.get("session_id") or "default")),
                True,
            )[-1],
        )
        self.bus.subscribe("proactive_triage", self._on_proactive_triage)

    def _on_proactive_triage(self, event: JarvisEvent) -> None:
        payload = event.payload or {}
        if payload.get("decision") != "notify":
            return
        summary = str(payload.get("summary") or "Proactive alert")
        score = float(payload.get("score") or 0.0)
        source = str(payload.get("source") or "triage")
        self.notifier.route(
            message=f"[{source}] {summary}",
            dedup_key=f"triage:{source}:{summary}",
            critical=score >= 0.95,
            target_channel=event.channel,
            metadata={"session_id": event.session_id, "source": source, "score": score},
        )

    def _triage_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.store.sweep_expired_approvals_to_digest()
                vision_daemon = getattr(self, "vision_daemon", None)
                if vision_daemon is not None and hasattr(vision_daemon, "sweep_expired_debug_frames"):
                    vision_daemon.sweep_expired_debug_frames()
                self.triage.tick()
            except Exception:
                pass
            self._stop_event.wait(self.triage_interval)

    def start_background_services(self, enable_triage_loop: bool = True) -> None:
            self._stop_event.clear()
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self.runner.run_forever,
                    kwargs={"stop_flag": self._stop_event.is_set},
                    name="JarvisTaskWorker",
                    daemon=True,
                )
                self._worker_thread.start()
            if enable_triage_loop and (self._triage_thread is None or not self._triage_thread.is_alive()):
                self._triage_thread = threading.Thread(
                    target=self._triage_loop,
                    name="JarvisTriageLoop",
                    daemon=True,
                )
                self._triage_thread.start()
            self.backup_runner.start()

    def stop_background_services(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        self.backup_runner.stop(timeout=timeout)
        langgraph_runner = getattr(self, "langgraph_runner", None)
        if langgraph_runner is not None and hasattr(langgraph_runner, "close"):
            try:
                langgraph_runner.close()
            except Exception:
                pass
        whatsapp_server = getattr(self, "whatsapp_server", None)
        if whatsapp_server is not None and hasattr(whatsapp_server, "stop"):
            try:
                whatsapp_server.stop()
            except Exception:
                pass
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        if self._triage_thread and self._triage_thread.is_alive():
            self._triage_thread.join(timeout=timeout)

    def submit_input(
        self,
        text: str,
        channel: str = "gui",
        session_id: str = "default",
        sender: str = "user",
        modality: str = "text",
        metadata: Optional[Dict[str, Any]] = None,
        sync_gui_files: bool = True,
    ) -> str:
        if sync_gui_files:
            self.bus.sync_status_file("Thinking...", channel=channel, session_id=session_id)
        msg = IncomingMessage(
            channel=channel,
            text=text,
            session_id=session_id,
            sender=sender,
            modality=modality,
            metadata=metadata or {},
        )
        return self.gateway.handle_message(msg, sync_gui_files=sync_gui_files)
