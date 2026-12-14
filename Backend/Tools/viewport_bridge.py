from __future__ import annotations

import base64
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PyQt5.QtCore import QObject, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QWidget

ROOT_DIR = Path(__file__).resolve().parents[2]
GENERATED_DIR = ROOT_DIR / "Data" / "Generated"

SOURCE_PRECEDENCE = {
    "—": 0,
    "Direct": 1,
    "Groq": 2,
    "Local Rules": 3,
}


def resolve_turn_source(sources: list[str]) -> str:
    """Precedence: Local Rules > Groq > Direct; fallback to '—'."""
    best = "—"
    best_rank = 0
    for src in sources or []:
        label = src if src in ("Direct", "Groq", "Local Rules") else "—"
        rank = SOURCE_PRECEDENCE.get(label, 0)
        if rank >= best_rank:
            best_rank = rank
            best = label
    return best


class ViewportBridge(QObject):
    """QWebChannel bridge between Python/PyQt5 and Frontend/Assets/viewer3d/index.html."""

    view_state_synced = pyqtSignal(dict)
    snapshot_saved = pyqtSignal(str, dict)
    viewport_ready = pyqtSignal(dict)

    def __init__(
        self,
        web_view: Any,
        on_source_update: Optional[Callable[[str], None]] = None,
        generated_dir: Path = GENERATED_DIR,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._web_view = web_view
        self._on_source_update = on_source_update
        self._generated_dir = generated_dir
        self._page_loaded = False
        self._queued_load: Optional[tuple[str, str, str]] = None
        self._pending_delta: Dict[str, Any] = {}

    def _run_js(self, script: str) -> None:
        if self._web_view is not None and hasattr(self._web_view, "page"):
            self._web_view.page().runJavaScript(script)

    @pyqtSlot(str)
    def onViewportReady(self, info_json: str) -> None:
        self._page_loaded = True
        info: Dict[str, Any] = {}
        try:
            parsed = json.loads(info_json or "{}")
            if isinstance(parsed, dict):
                info = parsed
        except Exception:
            info = {}

        if self._queued_load is not None:
            m_path, man_path, ovr_json = self._queued_load
            self._queued_load = None
            self._emit_load_js(m_path, man_path, ovr_json)

        if self._pending_delta:
            delta_copy = dict(self._pending_delta)
            self._pending_delta.clear()
            self._emit_delta_js(delta_copy)

        self.viewport_ready.emit(info)

    @pyqtSlot(str)
    def onViewStateSynced(self, state_json: str) -> None:
        try:
            state = json.loads(state_json or "{}")
            if isinstance(state, dict):
                self.view_state_synced.emit(state)
        except Exception:
            pass

    @pyqtSlot(str, str)
    def onSnapshotCaptured(self, data_url: str, meta_json: str) -> None:
        if not data_url or "," not in data_url:
            return
        try:
            _, b64_data = data_url.split(",", 1)
            raw_bytes = base64.b64decode(b64_data)
            self._generated_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            uniq = uuid.uuid4().hex[:6]
            out_file = self._generated_dir / f"snapshot_{stamp}_{uniq}.png"
            out_file.write_bytes(raw_bytes)

            meta: Dict[str, Any] = {}
            try:
                parsed_meta = json.loads(meta_json or "{}")
                if isinstance(parsed_meta, dict):
                    meta = parsed_meta
            except Exception:
                meta = {}

            self.snapshot_saved.emit(str(out_file), meta)
        except Exception:
            pass

    def _emit_load_js(self, model_path: str, manifest_path: str, overrides_json: str) -> None:
        js = (
            "if (window.jarvisViewport && typeof window.jarvisViewport.loadModel === 'function') {"
            f"  window.jarvisViewport.loadModel({json.dumps(model_path)}, {json.dumps(manifest_path or None)}, {overrides_json or '{}'});"
            "}"
        )
        self._run_js(js)

    def _emit_delta_js(self, delta: Dict[str, Any]) -> None:
        js = (
            "if (window.jarvisViewport && typeof window.jarvisViewport.applyDelta === 'function') {"
            f"  window.jarvisViewport.applyDelta({json.dumps(delta)});"
            "}"
        )
        self._run_js(js)

    @pyqtSlot(str, str, str)
    def loadModel(self, model_path: str, manifest_path: str = "", overrides_json: str = "{}") -> None:
        try:
            json.loads(overrides_json or "{}")
            clean_overrides = overrides_json or "{}"
        except Exception:
            clean_overrides = "{}"

        if not self._page_loaded:
            self._queued_load = (model_path or "", manifest_path or "", clean_overrides)
            return
        self._emit_load_js(model_path or "", manifest_path or "", clean_overrides)

    @pyqtSlot(str)
    def applyDelta(self, delta_json: str, mark_direct: bool = False) -> None:
        try:
            delta = json.loads(delta_json or "{}")
        except Exception:
            return
        if not isinstance(delta, dict) or not delta:
            return

        if mark_direct and callable(self._on_source_update):
            self._on_source_update("Direct")

        if not self._page_loaded:
            self._pending_delta.update(delta)
            return
        self._emit_delta_js(delta)

    @pyqtSlot()
    def requestSnapshot(self) -> None:
        self._run_js(
            "if (window.jarvisViewport && typeof window.jarvisViewport.captureSnapshot === 'function') {"
            "  window.jarvisViewport.captureSnapshot();"
            "}"
        )

    @pyqtSlot()
    def disposeModel(self) -> None:
        self._queued_load = None
        self._pending_delta.clear()
        self._run_js(
            "if (window.jarvisViewport && typeof window.jarvisViewport.disposeActiveModel === 'function') {"
            "  window.jarvisViewport.disposeActiveModel();"
            "}"
        )


class GlobalStatusStrip(QWidget):
    """Fixed 24px single source-of-truth bottom bar for MainWindow."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(24)
        self.setObjectName("GlobalStatusStrip")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 10, 0)
        layout.setSpacing(8)

        self.status_label = QLabel("Ready", self)
        self.status_label.setObjectName("GlobalStatusLabel")
        self.status_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)

        self.source_pill = QLabel("—", self)
        self.source_pill.setObjectName("SourcePill")
        self.source_pill.setAlignment(Qt.AlignVCenter | Qt.AlignCenter)
        self.set_source("—")

        layout.addWidget(self.status_label, 1)
        layout.addWidget(self.source_pill, 0)

        self.setStyleSheet(
            """
            #GlobalStatusStrip {
                background-color: #09111e;
                border-top: 1px solid rgba(125, 249, 255, 0.16);
            }
            #GlobalStatusLabel {
                color: #9fb7cc;
                font-size: 11px;
            }
            #SourcePill {
                padding: 1px 8px;
                border-radius: 9px;
                font-size: 10px;
                font-weight: 600;
            }
            """
        )

    def set_status(self, text: str) -> None:
        clean = (text or "").strip() or "Ready"
        self.status_label.setText(clean)

    def set_source(self, source: str) -> None:
        label = source if source in ("Direct", "Groq", "Local Rules") else "—"
        self.source_pill.setText(label)
        if label == "Groq":
            self.source_pill.setStyleSheet(
                "#SourcePill { background: rgba(56, 232, 255, 0.16); color: #7df9ff; border: 1px solid rgba(125, 249, 255, 0.45); }"
            )
        elif label == "Local Rules":
            self.source_pill.setStyleSheet(
                "#SourcePill { background: rgba(255, 193, 7, 0.16); color: #ffd54f; border: 1px solid rgba(255, 193, 7, 0.45); }"
            )
        elif label == "Direct":
            self.source_pill.setStyleSheet(
                "#SourcePill { background: rgba(129, 199, 132, 0.16); color: #a5d6a7; border: 1px solid rgba(129, 199, 132, 0.40); }"
            )
        else:
            self.source_pill.setStyleSheet(
                "#SourcePill { background: rgba(255, 255, 255, 0.05); color: #6c7f93; border: 1px solid rgba(255, 255, 255, 0.12); }"
            )


def attach_mainwindow_status_timer(
    main_window: Any,
    status_strip: GlobalStatusStrip,
    get_status_fn: Callable[[], str],
    interval_ms: int = 400,
) -> QTimer:
    """Single timer on MainWindow driving global status without duplicate timers in ChatSection."""
    def _tick() -> None:
        try:
            msg = get_status_fn()
            if msg:
                status_strip.set_status(str(msg))
        except Exception:
            pass

    timer = QTimer(main_window)
    timer.setInterval(interval_ms)
    timer.timeout.connect(_tick)
    timer.start()
    _tick()
    return timer
