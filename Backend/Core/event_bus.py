import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from Backend.Core.state_store import JarvisStateStore
from Backend.Core.file_utils import atomic_write_text


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JarvisEvent:
    event_type: str
    channel: str = "system"
    session_id: str = "default"
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now_iso)


EventHandler = Callable[[JarvisEvent], None]


class JarvisEventBus:
    """In-process pub/sub bus with optional state logging and Frontend/Files sync."""

    def __init__(
        self,
        store: Optional[JarvisStateStore] = None,
        files_dir: Optional[str] = None,
    ):
        self.store = store
        self.files_dir = files_dir or os.path.join(os.getcwd(), "Frontend", "Files")
        os.makedirs(self.files_dir, exist_ok=True)
        self._subscribers: Dict[str, List[EventHandler]] = {}
        self._wildcard_subscribers: List[EventHandler] = []

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        if event_type == "*":
            self._wildcard_subscribers.append(handler)
        else:
            self._subscribers.setdefault(event_type, []).append(handler)

    def publish(self, event: JarvisEvent, log_to_store: bool = True) -> None:
        if self.store and log_to_store and event.event_type in ("user_message", "assistant_message"):
            role = "user" if event.event_type == "user_message" else "assistant"
            text = str(event.payload.get("text", ""))
            if text:
                self.store.log_interaction(
                    session_id=event.session_id,
                    channel=event.channel,
                    role=role,
                    content=text,
                    metadata=event.payload.get("metadata", {}),
                )

        for handler in self._subscribers.get(event.event_type, []):
            handler(event)
        for handler in self._wildcard_subscribers:
            handler(event)

    # --- File-Bridge Helpers (Frontend/Files) ---
    def sync_status_file(self, status_text: str, channel: str = "gui", session_id: str = "default") -> None:
        status_path = os.path.join(self.files_dir, "Status.data")
        with open(status_path, "w", encoding="utf-8") as f:
            f.write(status_text)
        self.publish(
            JarvisEvent(
                event_type="status_changed",
                channel=channel,
                session_id=session_id,
                payload={"status": status_text},
            )
        )

    def sync_response_file(self, response_text: str, channel: str = "gui", session_id: str = "default") -> None:
        resp_path = os.path.join(self.files_dir, "responses.dat")
        atomic_write_text(resp_path, response_text)
        self.publish(
            JarvisEvent(
                event_type="assistant_message",
                channel=channel,
                session_id=session_id,
                payload={"text": response_text},
            ),
            log_to_store=False,
        )

    def set_mic_state(self, enabled: bool, channel: str = "gui", session_id: str = "default") -> None:
        mic_path = os.path.join(self.files_dir, "Mic.data")
        value = "True" if enabled else "False"
        with open(mic_path, "w", encoding="utf-8") as f:
            f.write(value)
        self.publish(
            JarvisEvent(
                event_type="mic_toggled",
                channel=channel,
                session_id=session_id,
                payload={"enabled": enabled},
            )
        )

    def read_image_trigger(self) -> tuple[str, bool]:
        img_path = os.path.join(self.files_dir, "ImageGeneration.data")
        try:
            with open(img_path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if "," not in raw:
                return "", False
            prompt, status = raw.rsplit(",", 1)
            return prompt.strip(), status.strip().lower() == "true"
        except FileNotFoundError:
            return "", False

    def reset_image_trigger(self, prompt: str = "") -> None:
        img_path = os.path.join(self.files_dir, "ImageGeneration.data")
        with open(img_path, "w", encoding="utf-8") as f:
            f.write(f"{prompt},False")
