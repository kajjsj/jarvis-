import glob
import hashlib
import json
import logging
import mimetypes
import os
import re
import shutil
import threading
import socketserver
import subprocess
import sys
import tempfile
import time
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote, unquote, urlsplit
from dotenv import dotenv_values
from PyQt5.QtCore import (
    QEasingCurve,
    QObject,
    QPropertyAnimation,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    pyqtSignal,
    pyqtSlot,
)
from PyQt5.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QMovie,
    QPixmap,
    QTextBlockFormat,
    QTextCharFormat,
)
from PyQt5.QtWebChannel import QWebChannel
from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineView
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
import Backend.SpeechToText as stt
#from Frontend.chat_helpers import infer_message_role

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Backend.Core.bootstrap import create_jarvis_runtime
from Backend.Core.voice_bridge import MicVoiceBridge
from Backend.Core.voice_state import (
    ASSISTANT_SPEAKING,
    begin_assistant_speech,
    end_assistant_speech,
)
from Backend.Core.path_utils import normalize_win_path
from Backend.Core.file_utils import atomic_write_text
from Frontend.chat_response_utils import sanitize_chat_display_text
from Frontend.chat_helpers import format_chat_line, infer_message_role

try:
    from Backend.Tools.viewport_bridge import (
        GlobalStatusStrip,
        ViewportBridge,
        attach_mainwindow_status_timer,
    )
except ImportError:
    class GlobalStatusStrip(QFrame):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFixedHeight(24)
            self._layout = QHBoxLayout(self)
            self._layout.setContentsMargins(10, 0, 10, 0)
            self.status_label = QLabel("Ready", self)
            self.source_pill = QLabel("—", self)
            self._layout.addWidget(self.status_label, 1)
            self._layout.addWidget(self.source_pill, 0)

        def set_status(self, text: str) -> None:
            self.status_label.setText((text or "").strip() or "Ready")

        def set_source(self, source: str) -> None:
            self.source_pill.setText(source if source in ("Direct", "Groq", "Local Rules") else "—")

    class ViewportBridge(QObject):
        view_state_changed = pyqtSignal(dict)
        snapshot_saved = pyqtSignal(str, dict)
        viewport_ready = pyqtSignal(dict)

        def __init__(self, web_view, on_source_update=None, generated_dir=None, parent=None):
            super().__init__(parent)
            self._web_view = web_view
            self._on_source_update = on_source_update

        def loadModel(self, model_path: str, manifest_path: str = "", overrides_json: str = "{}") -> None:
            pass

        def applyDelta(self, delta_json: str, mark_direct: bool = False) -> None:
            if mark_direct and callable(self._on_source_update):
                self._on_source_update("Direct")

        def requestSnapshot(self) -> None:
            pass

        def disposeModel(self) -> None:
            pass

    def attach_mainwindow_status_timer(main_window, status_strip, get_status_fn, interval_ms=400):
        def _tick():
            try:
                status_strip.set_status(str(get_status_fn() or "Ready"))
            except Exception:
                pass

        timer = QTimer(main_window)
        timer.setInterval(interval_ms)
        timer.timeout.connect(_tick)
        timer.start()
        _tick()
        return timer

def prepare_message_for_gui(message: str, role: str | None = None) -> str:
    clean = str(message or "").strip()
    if role == "assistant" or not clean.lower().startswith(("you:", "user:")):
        clean = sanitize_chat_display_text(clean, max_repeats=1)
    return clean

_LAST_3D_TURN_SIG: Optional[tuple[str, float]] = None

# ... [existing imports and helper functions] ...

def _resolve_speak_fn():
    """Safely resolves the TextToSpeech callable from the backend."""
    try:
        from Backend.TextToSpeech import TextToSpeech as speak_fn
        return speak_fn if callable(speak_fn) else None
    except Exception:
        return None

def speak_assistant_reply(text: str, speak_fn=None) -> None:
    """Dispatches assistant speech on a background thread without blocking Qt."""
    clean = str(text or "").strip()
    if not clean:
        return
    
    # Strip "Jarvis: " prefix if present so he doesn't say his own name first
    prefix = f"{Assistantname}:"
    if clean.lower().startswith(prefix.lower()):
        clean = clean.split(":", 1)[1].strip()
    if not clean:
        return

    fn = speak_fn if callable(speak_fn) else _resolve_speak_fn()
    if not callable(fn):
        return

    def _run_speech() -> None:
        try:
            fn(clean)
        except Exception:
            pass

    threading.Thread(target=_run_speech, name="JarvisTtsWorker", daemon=True).start()

def _3d_turn_signature(text: str, payload: Dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "text": " ".join((text or "").lower().split()),
            "model_path": payload.get("model_path"),
            "manifest_path": payload.get("manifest_path"),
            "actions": payload.get("actions") or {},
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def _extract_3d_payload(runtime_res: Any) -> Optional[Dict[str, Any]]:
    if isinstance(runtime_res, dict):
        if runtime_res.get("ok") is False:
            return None
        payload = runtime_res.get("payload_3d")
        if isinstance(payload, dict):
            return payload
        if "model_path" in runtime_res or "actions" in runtime_res:
            return runtime_res
    payload = getattr(runtime_res, "payload_3d", None)
    if isinstance(payload, dict):
        return payload
    return None


def dispatch_3d_turn_to_window(
    main_window: Any,
    text: str,
    runtime_result: Any = None,
    dedup_window_sec: float = 1.5,
) -> Optional[Dict[str, Any]]:
    global _LAST_3D_TURN_SIG
    clean_text = (text or "").strip()
    payload = _extract_3d_payload(runtime_result)

    if not isinstance(payload, dict):
        return None
        
    has_model = bool(payload.get("model_path"))
    actions = payload.get("actions") if isinstance(payload.get("actions"), dict) else {}
    if not has_model and not actions:
        return None
        
    sig = _3d_turn_signature(clean_text, payload)
    now = time.monotonic()
    if _LAST_3D_TURN_SIG is not None:
        prev_sig, prev_ts = _LAST_3D_TURN_SIG
        if prev_sig == sig and (now - prev_ts) < dedup_window_sec:
            return None
            
    _LAST_3D_TURN_SIG = (sig, now)

    def _apply_on_ui() -> None:
        win = main_window
        if win is None:
            return
        source = payload.get("source")
        if source in ("Direct", "Groq", "Local Rules") and hasattr(win, "set_turn_source"):
            win.set_turn_source(source)
        models_screen = getattr(win, "models_3d_screen", None)
        if models_screen is not None and hasattr(models_screen, "apply_3d_turn_payload"):
            models_screen.apply_3d_turn_payload(payload)

    QTimer.singleShot(0, _apply_on_ui)
    return payload

def _load_speech_fn():
    for mod_name in ("Backend.STT", "Backend.SpeechToText"):
        try:
            mod = __import__(mod_name, fromlist=["SpeechRecognition"])
            fn = getattr(mod, "SpeechRecognition", None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None

SpeechRecognition = _load_speech_fn()

env_vars = dotenv_values(".env")
Assistantname = env_vars.get("AssistantName", "Jarvis")
current_dir = os.getcwd()
old_chat_message = ""
TempDirPath = os.path.join(current_dir, "Frontend", "Files")
GraphicsDirPath = os.path.join(current_dir, "Frontend", "Graphics")
VIEWER_3D_HTML = os.path.abspath(
    os.path.join(current_dir, "Frontend", "Assets", "viewer3d", "index.html")
)
GENERATED_IMAGES_DIR = os.path.join(ROOT_DIR, "Data", "Generated")
MODELS_3D_DIR = os.path.join(ROOT_DIR, "Data", "workspace", "models")

for _dir in (TempDirPath, GraphicsDirPath, GENERATED_IMAGES_DIR, MODELS_3D_DIR):
    os.makedirs(_dir, exist_ok=True)

class _Viewer3DRequestHandler(SimpleHTTPRequestHandler):
    models_directory: Optional[str] = None

    def guess_type(self, path: str) -> str:
        lower = path.lower()
        if lower.endswith((".js", ".mjs")):
            return "application/javascript; charset=utf-8"
        if lower.endswith(".json"):
            return "application/json; charset=utf-8"
        if lower.endswith(".glb"):
            return "model/gltf-binary"
        if lower.endswith(".gltf"):
            return "model/gltf+json"
        content_type, _ = mimetypes.guess_type(path)
        return content_type or "application/octet-stream"

    def translate_path(self, path: str) -> str:
        request_path = urlsplit(path).path
        models_directory = self.models_directory
        if models_directory and request_path.startswith("/models/"):
            root = os.path.realpath(models_directory)
            relative_path = unquote(request_path[len("/models/"):])
            translated = os.path.realpath(
                os.path.join(root, *relative_path.split("/"))
            )
        else:
            root = os.path.realpath(self.directory)
            translated = os.path.realpath(super().translate_path(request_path))
        try:
            common_path = os.path.commonpath((root, translated))
        except ValueError:
            return ""
        if os.path.normcase(common_path) != os.path.normcase(root):
            return ""
        return translated

    def log_message(self, format: str, *args: Any) -> None:
        return

class _LocalViewer3DServer:
    class _ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    def __init__(self, directory: str, models_directory: Optional[str] = None):
        self.directory = os.path.abspath(directory)
        self.models_directory = (
            os.path.abspath(models_directory) if models_directory else None
        )
        self._httpd: Optional[socketserver.BaseServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: Optional[int] = None

    def start(self) -> Optional[str]:
        if self._httpd is not None and self.port is not None:
            return self.base_url()
        if not os.path.isdir(self.directory):
            return None
        directory = self.directory
        models_root = self.models_directory

        class _BoundHandler(_Viewer3DRequestHandler):
            models_directory = models_root
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=directory, **kwargs)
            def handle(self) -> None:
                try:
                    super().handle()
                except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                    pass

        try:
            server = self._ThreadingHTTPServer(("127.0.0.1", 0), _BoundHandler)
            self.port = int(server.server_address[1])
            self._httpd = server
            self._thread = threading.Thread(
                target=server.serve_forever,
                name="Viewer3DLoopbackServer",
                daemon=True,
            )
            self._thread.start()
            return self.base_url()
        except (OSError, RuntimeError):
            logging.getLogger(__name__).exception("Could not start the 3D viewer loopback server")
            self.stop()
            return None

    def base_url(self) -> Optional[str]:
        if self.port is None:
            return None
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        server = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        self.port = None
        if server is None:
            return
        if thread is not None and thread.is_alive():
            try:
                server.shutdown()
            except OSError:
                logging.getLogger(__name__).exception("Could not stop the 3D viewer loopback server")
        try:
            server.server_close()
        except OSError:
            logging.getLogger(__name__).exception("Could not close the 3D viewer loopback server")
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

def TempDirectoryPath(filename: str) -> str:
    return os.path.join(TempDirPath, filename)

def GraphicsDirectoryPath(filename: str) -> str:
    return os.path.join(GraphicsDirPath, filename)

def resolve_existing_file(candidates: List[str], default_name: str) -> str:
    for name in candidates:
        path = TempDirectoryPath(name)
        if os.path.exists(path):
            return path
    return TempDirectoryPath(default_name)

def SetMicrophoneStatus(command: str) -> None:
    with open(TempDirectoryPath("Mic.data"), "w", encoding="utf-8") as file:
        file.write(str(command))

def GetMicrophoneStatus() -> str:
    try:
        with open(TempDirectoryPath("Mic.data"), "r", encoding="utf-8") as file:
            return file.read().strip()
    except FileNotFoundError:
        return "False"

def SetAssistantStatus(status: str) -> None:
    status_path = resolve_existing_file(["Status.data", "status.data"], "Status.data")
    with open(status_path, "w", encoding="utf-8") as file:
        file.write(str(status))

def GetAssistantStatus() -> str:
    status_path = resolve_existing_file(["Status.data", "status.data"], "Status.data")
    try:
        with open(status_path, "r", encoding="utf-8") as file:
            content = file.read().strip()
            return content if content else "Ready"
    except FileNotFoundError:
        return "Ready"

def MicButtonOn() -> None:
    SetMicrophoneStatus("True")

def MicButtonOff() -> None:
    SetMicrophoneStatus("False")

def dispatch_to_runtime(runtime, text: str, channel: str, modality: str) -> None:
    if not runtime or not text:
        return
    SetAssistantStatus("Thinking...")
    if hasattr(runtime, "submit_input"):
        response = runtime.submit_input(text, channel=channel, modality=modality)
    elif hasattr(runtime, "handle_input"):
        response = runtime.handle_input(text, channel=channel, modality=modality)
    elif hasattr(runtime, "process_query"):
        response = runtime.process_query(text, channel=channel, modality=modality)
    elif hasattr(runtime, "submit"):
        response = runtime.submit(text, channel=channel, modality=modality)
    else:
        with open(TempDirectoryPath("GuiPrompt.data"), "w", encoding="utf-8") as f:
            f.write(f"{channel}|{modality}|{text}")
        response = None

    if response:
        responses_path = resolve_existing_file(["responses.dat", "Responses.data"], "responses.dat")
        atomic_write_text(responses_path, f"{Assistantname}: {response}")
            
    next_status = "Listening..." if GetMicrophoneStatus().lower() == "true" else "Ready"
    SetAssistantStatus(next_status)

class MicWatcherThread(QThread):
    transcript_captured = pyqtSignal(str)

    def __init__(self, runtime, parent=None):
        super().__init__(parent)
        self.runtime = runtime
        self._running = True

    def run(self):
        while self._running:
            if GetMicrophoneStatus().lower() == "true" and SpeechRecognition is not None:
                SetAssistantStatus("Listening...")
                try:
                    transcript = SpeechRecognition()
                    if transcript and GetMicrophoneStatus().lower() == "true":
                        self.transcript_captured.emit(transcript)
                        dispatch_to_runtime(self.runtime, transcript, channel="voice", modality="voice")
                except Exception:
                    SetAssistantStatus("Voice Error")
            self.msleep(150)

    def stop(self):
        self._running = False
        self.wait(1000)

def init_global_status_bar(main_window, get_status_fn, interval_ms: int = 400, get_mic_fn=None):
    if not hasattr(main_window, "stacked_widget") or not hasattr(main_window, "right_layout"):
        return None, None
    status_strip = GlobalStatusStrip(main_window)
    main_window.right_layout.addWidget(status_strip)

    def _on_status_tick() -> str:
        text = get_status_fn() or "Ready"
        initial_screen = getattr(main_window, "initial_screen", None)
        if initial_screen is not None:
            if hasattr(initial_screen, "set_status_text"):
                initial_screen.set_status_text(text)
            if callable(get_mic_fn) and hasattr(initial_screen, "sync_mic_from_disk"):
                mic_active = str(get_mic_fn() or "").strip().lower() == "true"
                initial_screen.sync_mic_from_disk(mic_active)
        chat_sec = getattr(getattr(main_window, "message_screen", None), "chat_section", None)
        if chat_sec is not None and hasattr(chat_sec, "set_status_text"):
            chat_sec.set_status_text(text)
        return text

    timer = attach_mainwindow_status_timer(
        main_window=main_window,
        status_strip=status_strip,
        get_status_fn=_on_status_tick,
        interval_ms=interval_ms,
    )
    main_window.status_strip = status_strip
    main_window.status_timer = timer
    return status_strip, timer

class ChatSection(QWidget):
    def __init__(self, parent=None, runtime=None):
        super().__init__(parent)
        self.runtime = runtime
        self._last_response_snapshot = ""
        self._rendered_response_records: set[str] = set()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
        self.setStyleSheet("background-color: black;")

        self.chat_text_edit = QTextEdit()
        self.chat_text_edit.setReadOnly(True)
        self.chat_text_edit.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.chat_text_edit.setFrameStyle(QFrame.Shape.NoFrame)
        font = QFont()
        font.setPointSize(13)
        self.chat_text_edit.setFont(font)
        self.chat_text_edit.setStyleSheet("""
            QTextEdit {
                background-color: black;
                color: white;
                border: none;
            }
            QScrollBar:vertical {
                border: none;
                background: black;
                width: 10px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: white;
                min-height: 20px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                background: black;
                height: 10px;
            }
            QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {
                border: none;
                background: none;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }
        """)
        layout.addWidget(self.chat_text_edit)

        gif_path = GraphicsDirectoryPath("Jarvis.gif")
        self.gif_label = QLabel()
        self.gif_label.setStyleSheet("border: none;")
        if os.path.exists(gif_path):
            movie = QMovie(gif_path)
            movie.setScaledSize(QSize(500, 280))
            self.gif_label.setMovie(movie)
            movie.start()
        else:
            self.gif_label.setText("[ Jarvis.gif Missing in Frontend\\Graphics ]")
            self.gif_label.setStyleSheet("color: gray; font-size: 14px; border: none;")
        self.gif_label.setFixedSize(500, 280)
        self.gif_label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)

        self.label = QLabel("Ready")
        self.label.setStyleSheet("color: white; font-size: 16px; border: none;")
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        orb_column = QVBoxLayout()
        orb_column.setContentsMargins(0, 0, 0, 0)
        orb_column.setSpacing(4)
        orb_column.addWidget(self.label)
        orb_column.addWidget(self.gif_label)
        orb_holder = QWidget()
        orb_holder.setLayout(orb_column)
        orb_holder.setFixedWidth(500)

        orb_row = QHBoxLayout()
        orb_row.setContentsMargins(0, 0, 0, 0)
        orb_row.addStretch(1)
        orb_row.addWidget(orb_holder)
        layout.addLayout(orb_row)

        input_row = QHBoxLayout()
        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText("Type a message for Jarvis...")
        self.prompt_input.setStyleSheet(
            "QLineEdit { background-color: #141414; color: white; border: 1px solid #333; padding: 8px; border-radius: 6px; }"
        )
        self.prompt_input.returnPressed.connect(self.sendGuiPrompt)

        self.send_button = QPushButton("Send")
        self.send_button.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: white; border: none; padding: 8px 16px; border-radius: 6px; font-weight: bold; }"
        )
        self.send_button.clicked.connect(self.sendGuiPrompt)

        input_row.addWidget(self.prompt_input)
        input_row.addWidget(self.send_button)
        layout.addLayout(input_row)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.loadMessages)
        self.timer.start(100)
        QTimer.singleShot(150, self.restore_history_from_sources)

    def set_status_text(self, text: str) -> None:
        self.label.setText((text or "").strip() or "Ready")

    def set_runtime(self, runtime) -> None:
        self.runtime = runtime

    def clear_chat(self) -> None:
        self._last_response_snapshot = ""
        self._rendered_response_records.clear()
        self.chat_text_edit.clear()
        self.prompt_input.clear()
        responses_path = resolve_existing_file(["responses.dat", "Responses.data"], "responses.dat")
        try:
            atomic_write_text(responses_path, "")
        except OSError:
            pass
        SetAssistantStatus("Ready")

    def restore_history_from_sources(self) -> None:
        if self.chat_text_edit.toPlainText().strip():
            return

        main_win = self.window()
        active_sid = getattr(main_win, "active_session_id", None) if main_win is not None else None
        store = getattr(self._get_runtime(), "store", None)

        lines: List[str] = []
        if store is not None and active_sid:
            for fn_name in ("get_recent_interactions", "get_recent_history", "list_interactions"):
                fn = getattr(store, fn_name, None)
                if callable(fn):
                    try:
                        rows = fn(session_id=active_sid, limit=100)
                        if isinstance(rows, list):
                            for r in rows:
                                if isinstance(r, dict):
                                    role = str(r.get("role") or "assistant")
                                    content = str(r.get("content") or r.get("message") or "").strip()
                                    if content:
                                        prefix = "You: " if role.lower() in ("user", "you") else f"{Assistantname}: "
                                        lines.append(f"{prefix}{content}")
                        break
                    except TypeError:
                        try:
                            rows = fn(limit=100)
                            if isinstance(rows, list):
                                for r in rows:
                                    if isinstance(r, dict) and str(r.get("session_id") or "") == str(active_sid):
                                        role = str(r.get("role") or "assistant")
                                        content = str(r.get("content") or r.get("message") or "").strip()
                                        if content:
                                            prefix = "You: " if role.lower() in ("user", "you") else f"{Assistantname}: "
                                            lines.append(f"{prefix}{content}")
                            break
                        except Exception:
                            pass
                    except Exception:
                        pass

        if not lines:
            responses_path = resolve_existing_file(["responses.dat", "Responses.data"], "responses.dat")
            if os.path.exists(responses_path):
                try:
                    with open(responses_path, "r", encoding="utf-8") as f:
                        raw = f.read()
                    if raw.strip():
                        self._last_response_snapshot = raw
                        for ln in raw.splitlines():
                            if ln.strip():
                                lines.append(ln.strip())
                except OSError:
                    pass

        prev_assistant_line = None
        for ln in lines:
            role = "user" if ln.lower().startswith(("you:", "user:")) else "assistant"
            if role == "assistant":
                if ln.strip() and ln.strip() == prev_assistant_line:
                    continue
                prev_assistant_line = ln.strip()
            else:
                prev_assistant_line = None
            self.addMessage(message=ln, role=role)

    def _get_runtime(self):
        if self.runtime is not None:
            return self.runtime
        parent_widget = self.parentWidget()
        if parent_widget is not None and getattr(parent_widget, "runtime", None) is not None:
            self.runtime = parent_widget.runtime
            return self.runtime
        top_win = self.window()
        if top_win is not None and getattr(top_win, "runtime", None) is not None:
            self.runtime = top_win.runtime
            return self.runtime
        return None

    def sendGuiPrompt(self) -> None:
        text = self.prompt_input.text().strip()
        if not text:
            return
        self.prompt_input.clear()
        self.addMessage(message=f"You: {text}", role="user")
        rt = self._get_runtime()
        if rt is None:
            SetAssistantStatus("Runtime unavailable")
            return
        self.send_button.setEnabled(False)
        SetAssistantStatus("Thinking...")
        main_win = self.window()
        active_sid = getattr(main_win, "active_session_id", None) if main_win is not None else None

        def _worker():
            runtime_res = None
            try:
                try:
                    runtime_res = rt.submit_input(
                        text,
                        channel="gui",
                        modality="text",
                        sync_gui_files=True,
                        session_id=active_sid,
                    )
                except TypeError:
                    runtime_res = rt.submit_input(
                        text,
                        channel="gui",
                        modality="text",
                        sync_gui_files=True,
                    )
                dispatch_3d_turn_to_window(main_win, text, runtime_result=runtime_res)
            finally:
                if hasattr(main_win, "refresh_chat_history_sidebar"):
                    QTimer.singleShot(0, main_win.refresh_chat_history_sidebar)
                next_status = "Listening..." if GetMicrophoneStatus().lower() == "true" else "Ready"
                QTimer.singleShot(0, lambda: SetAssistantStatus(next_status))
                QTimer.singleShot(0, lambda: self.send_button.setEnabled(True))

        threading.Thread(target=_worker, name="JarvisGuiSubmit", daemon=True).start()

    def _speak_reply_async(self, text: str) -> None:
        clean_text = str(text or "").strip()
        if not clean_text:
            return
        prefix = f"{Assistantname}:"
        if clean_text.lower().startswith(prefix.lower()):
            clean_text = clean_text[len(prefix):].strip()
        if not clean_text:
            return

        def _tts_worker() -> None:
            import time

            tts_started = time.perf_counter()
            begin_assistant_speech()
            try:
                try:
                    from Backend.TextToSpeech import TextToSpeech
                    TextToSpeech(clean_text)
                    print(f"[TIMING] gui tts={time.perf_counter() - tts_started:.2f}s", flush=True)
                    return
                except Exception:
                    pass
                try:
                    import subprocess
                    safe = clean_text.replace("'", "''")
                    cmd = (
                        "Add-Type -AssemblyName System.Speech; "
                        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        "$s.Volume = 100; "
                        f"$s.Speak('{safe}')"
                    )
                    subprocess.run(
                        ["powershell", "-NoProfile", "-Command", cmd],
                        check=False,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    print(f"[TIMING] gui tts_fallback={time.perf_counter() - tts_started:.2f}s", flush=True)
                except Exception:
                    print(f"[TIMING] gui tts_failed_after={time.perf_counter() - tts_started:.2f}s", flush=True)
            finally:
                end_assistant_speech()

        threading.Thread(target=_tts_worker, name="JarvisGuiTTS", daemon=True).start()

    def _dispatch_gui_assistant_speech(self, text: str, assistant_name: str) -> None:
        try:
            from main import speak_deduped as _main_speak_deduped
            _main_speak_deduped(text=text, assistant_name=assistant_name)
            return
        except Exception:
            pass

        # Fallback if GUI module is launched directly without main.py
        clean = " ".join(str(text or "").split()).strip()
        if not clean:
            return
        prefix = f"{assistant_name.lower()}:"
        if clean.lower().startswith(prefix):
            clean = clean.split(":", 1)[1].strip()
        if not clean:
            return

        def _fallback_worker() -> None:
            begin_assistant_speech()
            try:
                from Backend.TextToSpeech import TextToSpeech as _tts
                _tts(clean)
            except Exception:
                pass
            finally:
                end_assistant_speech()

        threading.Thread(target=_fallback_worker, name="JarvisGuiFallbackTTS", daemon=True).start()


    def loadMessages(self):
        responses_path = resolve_existing_file(
            ["responses.dat", "Responses.data"], "responses.dat"
        )
        try:
            with open(responses_path, "r", encoding="utf-8") as file:
                messages = file.read()
                previous = self._last_response_snapshot
                if not messages or previous == messages:
                    return
                if previous and messages.startswith(previous):
                    new_messages = messages[len(previous):]
                else:
                    # The producer replaced/truncated the shared file. Re-scan
                    # its contents; already-rendered lines are filtered below.
                    new_messages = messages

                existing_text = self.chat_text_edit.toPlainText()
                existing_lines = {
                    ln.strip() for ln in existing_text.splitlines() if ln.strip()
                }

                records: List[str] = []
                for line in new_messages.splitlines():
                    if not line.strip():
                        continue
                    lowered = line.lstrip().lower()
                    starts_message = lowered.startswith(
                        (f"{Assistantname.lower()}:", "you:", "user:")
                    )
                    if starts_message or not records:
                        records.append(line.strip())
                    else:
                        # Preserve wrapped/multiline reply text as one chat
                        # bubble instead of turning every physical line into
                        # a separate assistant message.
                        records[-1] += "\n" + line.strip()

                for record in records:
                    clean = format_chat_line(record)
                    if not clean or clean in self._rendered_response_records or clean in existing_lines:
                        continue

                    role = infer_message_role(clean)
                    self.addMessage(message=clean, role=role)
                    self._rendered_response_records.add(clean)
                    existing_lines.add(clean)

                    if role == "assistant":
                        self._dispatch_gui_assistant_speech(clean, Assistantname)

                self._last_response_snapshot = messages
        except FileNotFoundError:
            pass

    def addMessage(self, message, color=None, role: Optional[str] = None):
        if role is None:
            low = str(message).strip().lower()
            role = "user" if low.startswith(("you:", "user:")) else "assistant"
        message = prepare_message_for_gui(message, role)
        is_user = role == "user"
        resolved_color = color or ("#38e8ff" if is_user else "#f0fbff")
        cursor = self.chat_text_edit.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        if cursor.position() > 0:
            cursor.insertBlock()
        char_format = QTextCharFormat()
        char_format.setForeground(QColor(resolved_color))
        block_format = QTextBlockFormat()
        block_format.setTopMargin(8)
        block_format.setBottomMargin(4)
        if is_user:
            block_format.setAlignment(Qt.AlignmentFlag.AlignRight)
            block_format.setLeftMargin(120)
            block_format.setRightMargin(12)
        else:
            block_format.setAlignment(Qt.AlignmentFlag.AlignLeft)
            block_format.setLeftMargin(12)
            block_format.setRightMargin(120)
        cursor.setBlockFormat(block_format)
        cursor.setCharFormat(char_format)
        cursor.insertText(message)
        self.chat_text_edit.setTextCursor(cursor)
        self.chat_text_edit.ensureCursorVisible()

class InitialScreen(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._syncing_mic = False
        content_layout = QVBoxLayout(self)
        content_layout.setContentsMargins(20, 20, 20, 20)
        content_layout.setSpacing(15)
        content_layout.addStretch(1)

        gif_path = GraphicsDirectoryPath("Jarvis.gif")
        gif_label = QLabel()
        if os.path.exists(gif_path):
            movie = QMovie(gif_path)
            movie.setScaledSize(QSize(1000, 590))
            gif_label.setMovie(movie)
            movie.start()
        else:
            gif_label.setText("[ Jarvis.gif Missing ]")
            gif_label.setStyleSheet("color: gray; font-size: 16px;")
        gif_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content_layout.addWidget(gif_label, alignment=Qt.AlignmentFlag.AlignCenter)

        self.label = QLabel("")
        self.label.setStyleSheet("color: white; font-size: 16px;")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content_layout.addWidget(self.label, alignment=Qt.AlignmentFlag.AlignCenter)

        self.icon_button = QPushButton()
        self.icon_button.setFixedSize(90, 90)
        self.icon_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.icon_button.setStyleSheet("background: transparent; border: none;")
        self.mic_enabled = False
        self.update_mic_visuals()
        self.icon_button.clicked.connect(self.toggle_icon)
        content_layout.addWidget(self.icon_button, alignment=Qt.AlignmentFlag.AlignCenter)
        content_layout.addStretch(1)
        self.setStyleSheet("background-color: black;")

    def set_status_text(self, text: str) -> None:
        clean = (text or "").strip()
        self.label.setText(clean if clean and clean.lower() != "ready" else "")

    def sync_mic_from_disk(self, mic_active: bool) -> None:
        desired = bool(mic_active)
        if desired == self.mic_enabled:
            return
        self._syncing_mic = True
        try:
            self.mic_enabled = desired
            self.update_mic_visuals()
        finally:
            self._syncing_mic = False

    def update_mic_visuals(self):
        icon_name = "Mic_on.png" if self.mic_enabled else "Mic_off.png"
        icon_path = GraphicsDirectoryPath(icon_name)
        pixmap = QPixmap(icon_path)
        if os.path.exists(icon_path) and not pixmap.isNull():
            scaled = pixmap.scaled(
                52,
                52,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.icon_button.setIcon(QIcon(scaled))
            self.icon_button.setIconSize(QSize(52, 52))
            self.icon_button.setText("")
        else:
            label_text = "MIC ON" if self.mic_enabled else "MIC OFF"
            border_color = "#38e8ff" if self.mic_enabled else "#666666"
            self.icon_button.setText(label_text)
            self.icon_button.setStyleSheet(
                f"color: white; border: 2px solid {border_color}; border-radius: 45px; font-weight: bold;"
            )

    def toggle_icon(self):
        if self._syncing_mic:
            return
        self.mic_enabled = not self.mic_enabled
        if self.mic_enabled:
            MicButtonOn()
            SetAssistantStatus("Listening...")
        else:
            MicButtonOff()
            SetAssistantStatus("Ready")
        self.update_mic_visuals()

class MessageScreen(QWidget):
    def __init__(self, parent=None, runtime=None):
        super().__init__(parent)
        self.runtime = runtime
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.chat_section = ChatSection(parent=self, runtime=runtime)
        layout.addWidget(self.chat_section)
        self.setStyleSheet("background-color: black;")

    def set_runtime(self, runtime) -> None:
        self.runtime = runtime
        if self.chat_section is not None:
            self.chat_section.set_runtime(runtime)

    def clear_chat(self) -> None:
        if self.chat_section is not None:
            self.chat_section.clear_chat()

class ClickableMediaCard(QFrame):
    def __init__(self, image_path: str, on_open, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.on_open = on_open
        self.setProperty("class", "media-card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and callable(self.on_open):
            self.on_open(self.image_path)
            event.accept()
            return
        super().mousePressEvent(event)

class LibraryScreen(QWidget):
    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
    DOC_EXTS = {".txt", ".md", ".pdf", ".doc", ".docx", ".csv", ".json", ".py", ".html"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("""
            LibraryScreen {
                background-color: #03060e;
                color: #f0fbff;
            }
            QScrollArea {
                border: none;
                background: transparent;
            }
            QLabel.section-title {
                color: #f0fbff;
                font-size: 16px;
                font-weight: 700;
                padding-top: 4px;
            }
            QPushButton.doc-card {
                background-color: #0b111e;
                border: 1px solid rgba(125, 249, 255, 0.14);
                border-radius: 12px;
                padding: 12px 14px;
                text-align: left;
                color: #f0fbff;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton.doc-card:hover {
                background-color: #111b30;
                border-color: rgba(56, 232, 255, 0.42);
            }
            QFrame.media-card {
                background-color: #0b111e;
                border: 1px solid rgba(125, 249, 255, 0.14);
                border-radius: 10px;
            }
            QLabel.media-caption {
                color: #b8d8eb;
                font-size: 11px;
            }
        """)
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(24, 18, 24, 20)
        outer_layout.setSpacing(14)

        header_row = QHBoxLayout()
        title_label = QLabel("Library")
        title_label.setStyleSheet("color: #f0fbff; font-size: 22px; font-weight: 700;")
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(56, 232, 255, 0.12);
                color: #f0fbff;
                border: 1px solid rgba(125, 249, 255, 0.3);
                border-radius: 8px;
                padding: 6px 14px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(56, 232, 255, 0.22);
            }
        """)
        refresh_btn.clicked.connect(self._on_manual_refresh)
        header_row.addWidget(title_label)
        header_row.addStretch(1)
        header_row.addWidget(refresh_btn)
        outer_layout.addLayout(header_row)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content_widget = QWidget()
        content_widget.setStyleSheet("background: transparent;")
        self.content_layout = QVBoxLayout(content_widget)
        self.content_layout.setContentsMargins(0, 0, 8, 0)
        self.content_layout.setSpacing(18)

        docs_heading = QLabel("Documents")
        docs_heading.setProperty("class", "section-title")
        self.content_layout.addWidget(docs_heading)
        self.docs_container = QVBoxLayout()
        self.docs_container.setSpacing(8)
        self.content_layout.addLayout(self.docs_container)

        media_heading = QLabel("Media")
        media_heading.setProperty("class", "section-title")
        self.content_layout.addWidget(media_heading)
        self.media_grid = QGridLayout()
        self.media_grid.setSpacing(10)
        self.content_layout.addLayout(self.media_grid)
        self.content_layout.addStretch(1)
        scroll.setWidget(content_widget)
        outer_layout.addWidget(scroll, 1)
        self.refresh_library()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_library()

    def _on_manual_refresh(self) -> None:
        main_win = self.window()
        if hasattr(main_win, "set_turn_source"):
            main_win.set_turn_source(None)
        self.refresh_library()

    def _clear_layout(self, layout: QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def _open_path(self, path: str) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def refresh_library(self) -> None:
        self._clear_layout(self.docs_container)
        self._clear_layout(self.media_grid)
        doc_files = []
        media_files = []
        if os.path.isdir(TempDirPath):
            for entry in sorted(os.listdir(TempDirPath)):
                full_path = os.path.join(TempDirPath, entry)
                if os.path.isfile(full_path) and os.path.splitext(entry)[1].lower() in self.DOC_EXTS:
                    doc_files.append(full_path)
        if os.path.isdir(GENERATED_IMAGES_DIR):
            for entry in sorted(os.listdir(GENERATED_IMAGES_DIR), reverse=True):
                full_path = os.path.join(GENERATED_IMAGES_DIR, entry)
                if os.path.isfile(full_path) and os.path.splitext(entry)[1].lower() in self.IMAGE_EXTS:
                    media_files.append(full_path)

        if not doc_files:
            empty_docs = QLabel("No documents found yet in Frontend/Files.")
            empty_docs.setStyleSheet("color: #7f9bb0; font-size: 13px;")
            self.docs_container.addWidget(empty_docs)
        else:
            for doc_path in doc_files[:12]:
                name = os.path.basename(doc_path)
                btn = QPushButton(f"<>   {name}")
                btn.setProperty("class", "doc-card")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _checked=False, p=doc_path: self._open_path(p))
                self.docs_container.addWidget(btn)

        if not media_files:
            empty_media = QLabel("No generated images yet in Data/Generated.")
            empty_media.setStyleSheet("color: #7f9bb0; font-size: 13px;")
            self.media_grid.addWidget(empty_media, 0, 0)
        else:
            cols = 4
            for idx, img_path in enumerate(media_files[:20]):
                card = ClickableMediaCard(img_path, self._open_path)
                card_layout = QVBoxLayout(card)
                card_layout.setContentsMargins(6, 6, 6, 6)
                card_layout.setSpacing(4)
                thumb = QLabel()
                thumb.setFixedHeight(110)
                thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
                pixmap = QPixmap(img_path)
                if not pixmap.isNull():
                    thumb.setPixmap(
                        pixmap.scaled(
                            170,
                            105,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
                else:
                    thumb.setText(os.path.splitext(img_path)[1].upper())
                caption = QLabel(os.path.basename(img_path))
                caption.setProperty("class", "media-caption")
                caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
                card_layout.addWidget(thumb)
                card_layout.addWidget(caption)
                self.media_grid.addWidget(card, idx // cols, idx % cols)


class _LoggingWebPage(QWebEnginePage):
    def __init__(self, logger, parent=None):
        super().__init__(parent)
        self._logger = logger

    def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
        lvl_name = getattr(level, "name", str(level))
        msg = f"[viewer3d:{lvl_name}] {message} ({sourceID}:{lineNumber})"
        if "Error" in lvl_name or "error" in str(message).lower():
            self._logger.error(msg)
        else:
            self._logger.info(msg)


class Models3DScreen(QWidget):
    MODEL_EXTS = {
        ".stl", ".obj", ".glb", ".gltf", ".fbx",
        ".3mf", ".ply", ".dae", ".step", ".stp", ".iges", ".igs", ".scad", ".blend"
    }
    SANDBOX_URL = "https://sandbox.babylonjs.com/"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.launch_target = "blender"
        self._syncing_controls = False
        self._paused_for_tab_hide = False
        self._explicitly_paused = False
        self.setStyleSheet("""
            Models3DScreen {
                background-color: #03060e;
                color: #f0fbff;
            }
            QScrollArea {
                border: none;
                background: transparent;
            }
            QFrame.model-card {
                background-color: #0b111e;
                border: 1px solid rgba(125, 249, 255, 0.14);
                border-radius: 10px;
            }
            QFrame.model-card:hover {
                background-color: #111b30;
                border-color: rgba(56, 232, 255, 0.42);
            }
            QPushButton.action-btn {
                background-color: rgba(56, 232, 255, 0.14);
                color: #f0fbff;
                border: 1px solid rgba(125, 249, 255, 0.32);
                border-radius: 8px;
                padding: 6px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton.action-btn:hover {
                background-color: rgba(56, 232, 255, 0.25);
            }
            QPushButton.mode-btn {
                background-color: rgba(255, 255, 255, 0.05);
                color: #b8d8eb;
                border: 1px solid rgba(125, 249, 255, 0.18);
                border-radius: 8px;
                padding: 6px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton.mode-btn[active="true"] {
                background-color: rgba(56, 232, 255, 0.24);
                color: #ffffff;
                border-color: rgba(56, 232, 255, 0.55);
            }
        """)
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(20, 14, 20, 16)
        outer_layout.setSpacing(10)

        header_row = QHBoxLayout()
        title_label = QLabel("3D Models")
        title_label.setStyleSheet("color: #f0fbff; font-size: 20px; font-weight: 700;")
        
        self.blender_mode_btn = QPushButton("Default: Blender")
        self.blender_mode_btn.setProperty("class", "mode-btn")
        self.blender_mode_btn.setProperty("active", "true")
        self.blender_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.blender_mode_btn.clicked.connect(lambda: self._set_launch_target("blender"))
        
        self.babylon_mode_btn = QPushButton("Default: Babylon.js")
        self.babylon_mode_btn.setProperty("class", "mode-btn")
        self.babylon_mode_btn.setProperty("active", "false")
        self.babylon_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.babylon_mode_btn.clicked.connect(lambda: self._set_launch_target("babylon"))
        
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setProperty("class", "action-btn")
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.clicked.connect(self._on_manual_refresh)
        
        header_row.addWidget(title_label)
        header_row.addStretch(1)
        header_row.addWidget(self.blender_mode_btn)
        header_row.addWidget(self.babylon_mode_btn)
        header_row.addWidget(refresh_btn)
        outer_layout.addLayout(header_row)

        self.web_view = QWebEngineView(self)
        self.web_view.setMinimumHeight(280)
        self.web_view.setStyleSheet("background-color: #050a14; border: 1px solid rgba(125, 249, 255, 0.16); border-radius: 10px;")
        
        self._console_logger = logging.getLogger(f"{__name__}.Viewer3DConsole")
        self.web_view.setPage(_LoggingWebPage(self._console_logger, self.web_view))
        
        self.channel = QWebChannel(self.web_view.page())
        self.viewport_bridge = ViewportBridge(
            web_view=self.web_view,
            on_source_update=self._mark_direct_source,
            generated_dir=GENERATED_IMAGES_DIR,
            parent=self,
        )
        self.channel.registerObject("viewportBridge", self.viewport_bridge)
        self.web_view.page().setWebChannel(self.channel)
        
        self._connect_view_state_sync()
        self.viewport_bridge.snapshot_saved.connect(self._on_snapshot_saved)

        self._viewer_server: Optional[_LocalViewer3DServer] = None
        if os.path.isfile(VIEWER_3D_HTML):
            self._viewer_server = _LocalViewer3DServer(
                os.path.dirname(VIEWER_3D_HTML),
                models_directory=MODELS_3D_DIR,
            )
            loopback_url = self._viewer_server.start()
            self.web_view.page().profile().clearHttpCache()
            if loopback_url:
                self.web_view.setUrl(QUrl(f"{loopback_url}/index.html"))
            else:
                self.web_view.setUrl(QUrl.fromLocalFile(VIEWER_3D_HTML))
        outer_layout.addWidget(self.web_view, 2)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(8)
        self.wireframe_btn = QPushButton("Wireframe")
        self.wireframe_btn.setCheckable(True)
        self.wireframe_btn.setProperty("class", "mode-btn")
        self.wireframe_btn.clicked.connect(self._on_wireframe_toggled)
        
        self.labels_btn = QPushButton("Labels")
        self.labels_btn.setCheckable(True)
        self.labels_btn.setChecked(True)
        self.labels_btn.setProperty("class", "mode-btn")
        self.labels_btn.clicked.connect(self._on_labels_toggled)
        
        self.pause_btn = QPushButton("Pause Spin")
        self.pause_btn.setCheckable(True)
        self.pause_btn.setProperty("class", "mode-btn")
        self.pause_btn.clicked.connect(self._on_pause_toggled)
        
        self.edges_btn = QPushButton("Edges")
        self.edges_btn.setCheckable(True)
        self.edges_btn.setProperty("class", "mode-btn")
        self.edges_btn.clicked.connect(self._on_edges_toggled)
        
        self.ortho_btn = QPushButton("Ortho")
        self.ortho_btn.setCheckable(True)
        self.ortho_btn.setProperty("class", "mode-btn")
        self.ortho_btn.clicked.connect(self._on_ortho_toggled)
        
        self.blueprint_btn = QPushButton("Blueprint")
        self.blueprint_btn.setCheckable(True)
        self.blueprint_btn.setProperty("class", "mode-btn")
        self.blueprint_btn.clicked.connect(self._on_blueprint_toggled)
        
        explode_lbl = QLabel("Explode:")
        explode_lbl.setStyleSheet("color: #b8d8eb; font-size: 12px;")
        self.explode_slider = QSlider(Qt.Orientation.Horizontal)
        self.explode_slider.setRange(0, 100)
        self.explode_slider.setValue(0)
        self.explode_slider.setFixedWidth(120)
        self.explode_slider.valueChanged.connect(self._on_explode_changed)
        
        snap_btn = QPushButton("Snapshot")
        snap_btn.setProperty("class", "action-btn")
        snap_btn.clicked.connect(self._on_snapshot_clicked)
        
        controls_row.addWidget(self.wireframe_btn)
        controls_row.addWidget(self.edges_btn)
        controls_row.addWidget(self.ortho_btn)
        controls_row.addWidget(self.blueprint_btn)
        controls_row.addWidget(self.labels_btn)
        controls_row.addWidget(self.pause_btn)
        outer_layout.addLayout(controls_row)

        controls_row2 = QHBoxLayout()
        controls_row2.setSpacing(8)
        controls_row2.addWidget(explode_lbl)
        controls_row2.addWidget(self.explode_slider)
        controls_row2.addStretch(1)
        controls_row2.addWidget(snap_btn)
        outer_layout.addLayout(controls_row2)

        self.status_banner = QLabel("Data/workspace/models")
        self.status_banner.setStyleSheet("color: #7f9bb0; font-size: 12px;")
        outer_layout.addWidget(self.status_banner)

        self._registry = self._create_registry()
        self._active_history_id: Optional[str] = None

        send_row = QHBoxLayout()
        send_row.setSpacing(8)
        self.prompt_input_3d = QLineEdit()
        self.prompt_input_3d.setPlaceholderText(
            "Tell Jarvis what to build or change... (\"build me a cabin\", \"make it wider\")"
        )
        self.prompt_input_3d.setStyleSheet(
            "QLineEdit { background: rgba(255,255,255,0.05); color: #f0fbff;"
            " border: 1px solid rgba(125, 249, 255, 0.22); border-radius: 8px;"
            " padding: 7px 12px; font-size: 12px; }"
        )
        self.prompt_input_3d.returnPressed.connect(self._send_3d_prompt)
        self.send_button_3d = QPushButton("Send")
        self.send_button_3d.setProperty("class", "action-btn")
        self.send_button_3d.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_button_3d.clicked.connect(self._send_3d_prompt)
        send_row.addWidget(self.prompt_input_3d, 1)
        send_row.addWidget(self.send_button_3d)
        outer_layout.addLayout(send_row)

    def apply_3d_turn_payload(self, payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        model_path = normalize_win_path(payload.get("model_path"))
        manifest_path = normalize_win_path(payload.get("manifest_path"))
        actions = payload.get("actions")
        actions = actions if isinstance(actions, dict) else {}
        note = payload.get("note") or ""

        if "paused" in actions:
            self._explicitly_paused = bool(actions["paused"])
            if self._explicitly_paused:
                self._paused_for_tab_hide = False
        elif model_path:
            self._explicitly_paused = False
            self._paused_for_tab_hide = False

        if model_path:
            model_file = Path(model_path)
            if model_file.is_file():
                manifest_file = Path(manifest_path) if manifest_path else None
                manifest_url = (
                    self._to_viewer_url(str(manifest_file))
                    if manifest_file is not None and manifest_file.is_file()
                    else ""
                )
                model_url = self._to_viewer_url(str(model_file))
                self.viewport_bridge.loadModel(
                    model_url,
                    manifest_url,
                    json.dumps(actions) if actions else "{}",
                )
                self._handle_new_build_entry(payload.get("registry_id"))
                if hasattr(self, "status_banner") and self.status_banner is not None and note:
                    self.status_banner.setText(note)
                return
            
            missing_msg = f"Missing model file: {model_file}"
            logging.getLogger(__name__).warning("%s", missing_msg)
            if hasattr(self, "web_view") and self.web_view is not None and hasattr(self.web_view, "page"):
                js = (
                    "(() => {"
                    f" const detail = {json.dumps(missing_msg)};"
                    " const viewport = window.jarvisViewport;"
                    " if (viewport && typeof viewport.showError === 'function') {"
                    "   viewport.showError('missing_model', detail);"
                    " } else {"
                    "   const el = document.getElementById('error-overlay');"
                    "   const stage = document.getElementById('error-overlay-stage');"
                    "   const text = document.getElementById('error-overlay-detail');"
                    "   if (stage) stage.textContent = '[missing_model]';"
                    "   if (text) text.textContent = detail;"
                    "   if (el) el.classList.add('visible');"
                    " }"
                    "})()"
                )
                self.web_view.page().runJavaScript(js)
        else:
            missing_msg = None

        if actions:
            self.viewport_bridge.applyDelta(json.dumps(actions), mark_direct=False)

        if missing_msg:
            status_text = f"{note} — {missing_msg}" if note else missing_msg
            if hasattr(self, "status_banner") and self.status_banner is not None:
                self.status_banner.setText(status_text)
        elif note and hasattr(self, "status_banner") and self.status_banner is not None:
            self.status_banner.setText(note)

    def _to_viewer_url(self, local_path: str) -> str:
        clean_str = normalize_win_path(local_path)
        if not clean_str:
            return ""
        path = Path(clean_str)
        if not path.is_file():
            return ""
        server = self._viewer_server
        base_url = server.base_url() if server is not None else None
        if base_url:
            mounted_directories = [
                (Path(normalize_win_path(server.directory)), "/"),
            ]
            if server.models_directory:
                mounted_directories.append(
                    (Path(normalize_win_path(server.models_directory)), "/models/")
                )
            for root, url_prefix in mounted_directories:
                try:
                    relative_path = path.resolve().relative_to(root.resolve()).as_posix()
                except ValueError:
                    continue
                return f"{base_url}{url_prefix}{quote(relative_path, safe='/')}"
        return QUrl.fromLocalFile(str(path)).toString()

    def _mark_direct_source(self, source: str = "Direct") -> None:
        main_win = self.window()
        if hasattr(main_win, "set_turn_source"):
            main_win.set_turn_source(source)

    def _send_delta(self, delta: Dict[str, Any]) -> None:
        if self._syncing_controls:
            return
        self.viewport_bridge.applyDelta(json.dumps(delta), mark_direct=True)

    def _connect_view_state_sync(self) -> None:
        bridge = getattr(self, "viewport_bridge", None) or getattr(self, "bridge", None)
        if bridge is not None and hasattr(bridge, "view_state_synced"):
            try:
                bridge.view_state_synced.disconnect(self._on_view_state_synced)
            except Exception:
                pass
            bridge.view_state_synced.connect(self._on_view_state_synced)

    def _on_view_state_synced(self, state: Dict[str, Any]) -> None:
        """Sync viewport state to UI controls without triggering change/delta loops."""
        if not isinstance(state, dict):
            return

        sync_targets = []
        for attr in (
            "explode_slider",
            "wireframe_checkbox",
            "wireframe_btn",
            "edges_btn",
            "ortho_btn",
            "blueprint_btn",
            "labels_checkbox",
            "labels_btn",
            "pause_btn",
            "camera_combo",
        ):
            w = getattr(self, attr, None)
            if w is not None and hasattr(w, "blockSignals"):
                sync_targets.append(w)

        for w in sync_targets:
            w.blockSignals(True)
        try:
            if "explode" in state and isinstance(state["explode"], (int, float)):
                slider = getattr(self, "explode_slider", None)
                if slider is not None and hasattr(slider, "setValue"):
                    pct = int(round(max(0.0, min(1.0, float(state["explode"]))) * 100))
                    slider.setValue(pct)

            if "wireframe" in state:
                wf = bool(state["wireframe"])
                for name in ("wireframe_checkbox", "wireframe_btn"):
                    ctrl = getattr(self, name, None)
                    if ctrl is not None and hasattr(ctrl, "setChecked"):
                        ctrl.setChecked(wf)

            if "labels" in state:
                lbl = bool(state["labels"])
                for name in ("labels_checkbox", "labels_btn"):
                    ctrl = getattr(self, name, None)
                    if ctrl is not None and hasattr(ctrl, "setChecked"):
                        ctrl.setChecked(lbl)

            for key, btn_name in (("edges", "edges_btn"), ("ortho", "ortho_btn"), ("blueprint", "blueprint_btn")):
                if key in state:
                    ctrl = getattr(self, btn_name, None)
                    if ctrl is not None and hasattr(ctrl, "setChecked"):
                        ctrl.setChecked(bool(state[key]))

            if "paused" in state:
                paused = bool(state["paused"])
                p_btn = getattr(self, "pause_btn", None)
                if p_btn is not None:
                    if hasattr(p_btn, "setChecked"):
                        p_btn.setChecked(paused)
                    if hasattr(p_btn, "setText"):
                        p_btn.setText("Resume" if paused else "Pause")

            if "camera" in state and isinstance(state["camera"], str):
                cam_combo = getattr(self, "camera_combo", None)
                if cam_combo is not None and hasattr(cam_combo, "findText") and hasattr(cam_combo, "setCurrentIndex"):
                    idx = cam_combo.findText(state["camera"])
                    if idx >= 0:
                        cam_combo.setCurrentIndex(idx)
        finally:
            for w in sync_targets:
                w.blockSignals(False)

    def _sync_controls_from_state(self, state: Dict[str, Any]) -> None:
        self._syncing_controls = True
        try:
            if "wireframe" in state:
                val = bool(state["wireframe"])
                self.wireframe_btn.blockSignals(True)
                self.wireframe_btn.setChecked(val)
                self.wireframe_btn.setProperty("active", "true" if val else "false")
                self.wireframe_btn.style().unpolish(self.wireframe_btn)
                self.wireframe_btn.style().polish(self.wireframe_btn)
                self.wireframe_btn.blockSignals(False)
            if "labels" in state:
                val = bool(state["labels"])
                self.labels_btn.blockSignals(True)
                self.labels_btn.setChecked(val)
                self.labels_btn.setProperty("active", "true" if val else "false")
                self.labels_btn.style().unpolish(self.labels_btn)
                self.labels_btn.style().polish(self.labels_btn)
                self.labels_btn.blockSignals(False)
            if "paused" in state:
                val = bool(state["paused"])
                self.pause_btn.blockSignals(True)
                self.pause_btn.setChecked(val)
                self.pause_btn.setProperty("active", "true" if val else "false")
                self.pause_btn.style().unpolish(self.pause_btn)
                self.pause_btn.style().polish(self.pause_btn)
                self.pause_btn.blockSignals(False)
            if "explode" in state and isinstance(state["explode"], (int, float)):
                pct = max(0, min(100, int(round(float(state["explode"]) * 100))))
                self.explode_slider.blockSignals(True)
                self.explode_slider.setValue(pct)
                self.explode_slider.blockSignals(False)
        finally:
            self._syncing_controls = False

    def _on_wireframe_toggled(self, checked: bool) -> None:
        self.wireframe_btn.setProperty("active", "true" if checked else "false")
        self.wireframe_btn.style().unpolish(self.wireframe_btn)
        self.wireframe_btn.style().polish(self.wireframe_btn)
        self._send_delta({"wireframe": bool(checked)})

    def _on_edges_toggled(self, checked: bool) -> None:
        self.edges_btn.setProperty("active", "true" if checked else "false")
        self.edges_btn.style().unpolish(self.edges_btn)
        self.edges_btn.style().polish(self.edges_btn)
        self._send_delta({"edges": bool(checked)})

    def _on_ortho_toggled(self, checked: bool) -> None:
        self.ortho_btn.setProperty("active", "true" if checked else "false")
        self.ortho_btn.style().unpolish(self.ortho_btn)
        self.ortho_btn.style().polish(self.ortho_btn)
        self._send_delta({"ortho": bool(checked)})

    def _on_blueprint_toggled(self, checked: bool) -> None:
        self.blueprint_btn.setProperty("active", "true" if checked else "false")
        self.blueprint_btn.style().unpolish(self.blueprint_btn)
        self.blueprint_btn.style().polish(self.blueprint_btn)
        self._send_delta({"blueprint": bool(checked)})

    def _on_labels_toggled(self, checked: bool) -> None:
        self.labels_btn.setProperty("active", "true" if checked else "false")
        self.labels_btn.style().unpolish(self.labels_btn)
        self.labels_btn.style().polish(self.labels_btn)
        self._send_delta({"labels": bool(checked)})

    def _on_pause_toggled(self, checked: bool) -> None:
        self._explicitly_paused = bool(checked)
        self._paused_for_tab_hide = False
        self.pause_btn.setProperty("active", "true" if checked else "false")
        self.pause_btn.style().unpolish(self.pause_btn)
        self.pause_btn.style().polish(self.pause_btn)
        self._send_delta({"paused": bool(checked)})

    def _on_explode_changed(self, value: int) -> None:
        self._send_delta({"explode": max(0.0, min(1.0, value / 100.0))})

    def _on_snapshot_clicked(self) -> None:
        self._mark_direct_source("Direct")
        self.viewport_bridge.requestSnapshot()

    def _on_snapshot_saved(self, out_path: str, _meta: Dict[str, Any]) -> None:
        self._attach_snapshot_thumbnail(out_path)
        self.status_banner.setText(f"Saved snapshot: {os.path.basename(out_path)}")

    def showEvent(self, event):
        super().showEvent(event)
        if self._registry is not None:
            try:
                self._registry.adopt_orphans()
            except Exception:
                pass
        self.refresh_model_history()
        if self._paused_for_tab_hide and not self._explicitly_paused:
            self._paused_for_tab_hide = False
            self.viewport_bridge.applyDelta(json.dumps({"paused": False}), mark_direct=False)

    def hideEvent(self, event):
        super().hideEvent(event)
        if not self._explicitly_paused:
            self._paused_for_tab_hide = True
            self.viewport_bridge.applyDelta(json.dumps({"paused": True}), mark_direct=False)

    def stop_viewer_server(self) -> None:
        if self._viewer_server is not None:
            self._viewer_server.stop()
            self._viewer_server = None

    def closeEvent(self, event) -> None:
        self.stop_viewer_server()
        super().closeEvent(event)

    def _on_manual_refresh(self) -> None:
        main_win = self.window()
        if hasattr(main_win, "set_turn_source"):
            main_win.set_turn_source(None)
        self.refresh_model_history()
        self._sync_sidebar_history()

    def _set_launch_target(self, target: str) -> None:
        self.launch_target = target
        self.blender_mode_btn.setProperty("active", "true" if target == "blender" else "false")
        self.babylon_mode_btn.setProperty("active", "true" if target == "babylon" else "false")
        for btn in (self.blender_mode_btn, self.babylon_mode_btn):
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _load_in_viewer(self, file_path: str) -> None:
        norm_path = normalize_win_path(file_path)
        ext = os.path.splitext(norm_path)[1].lower()
        if ext not in (".glb", ".gltf"):
            self.status_banner.setText(
                f"{os.path.basename(norm_path)} can't render in the built-in viewer. Use its Blender or Babylon Sandbox button."
            )
            return
        sidecar_json = os.path.splitext(norm_path)[0] + ".json"
        manifest_url = self._to_viewer_url(sidecar_json) if os.path.isfile(sidecar_json) else ""
        model_url = self._to_viewer_url(norm_path)
        if not model_url:
            self.status_banner.setText("Could not map model to the 3D viewer URL.")
            return
        self.viewport_bridge.loadModel(model_url, manifest_url, "{}")
        self.status_banner.setText(f"Loaded in 3D Viewport: {os.path.basename(norm_path)}")

    def _find_blender_exe(self) -> Optional[str]:
        candidates: List[str] = []
        env_exe = os.environ.get("BLENDER_EXE", "").strip()
        if env_exe:
            candidates.append(env_exe)
        which_exe = shutil.which("blender")
        if which_exe:
            candidates.append(which_exe)
        roots = [
            os.environ.get("PROGRAMW6432", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
            r"C:\Program Files\Blender Foundation",
            r"C:\Program Files (x86)\Blender Foundation",
            r"C:\Program Files (x86)\Steam\steamapps\common\Blender",
            r"C:\Program Files\Steam\steamapps\common\Blender",
        ]
        for root in roots:
            if not root:
                continue
            candidates.extend([
                os.path.join(root, "blender.exe"),
                os.path.join(root, "Blender Foundation", "Blender", "blender.exe"),
                os.path.join(root, "Blender", "blender.exe"),
            ])
            candidates.extend(
                sorted(
                    glob.glob(os.path.join(root, "Blender Foundation", "Blender*", "blender.exe")),
                    reverse=True,
                )
            )
            candidates.extend(
                sorted(
                    glob.glob(os.path.join(root, "Programs", "Blender Foundation", "Blender*", "blender.exe")),
                    reverse=True,
                )
            )
        seen = set()
        for exe_path in candidates:
            norm = os.path.abspath(os.path.normpath(exe_path))
            if norm.lower() in seen:
                continue
            seen.add(norm.lower())
            if os.path.isfile(norm):
                return norm
        return None

    def _reveal_in_explorer(self, file_path: str) -> None:
        norm_path = os.path.normpath(file_path)
        if os.name == "nt":
            try:
                subprocess.Popen(["explorer", "/select,", norm_path])
                return
            except Exception:
                pass
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(norm_path)))

    def _open_in_blender(self, file_path: str) -> None:
        norm_path = os.path.abspath(os.path.normpath(file_path))
        ext = os.path.splitext(norm_path)[1].lower()
        blender_exe = self._find_blender_exe()
        if not blender_exe:
            self.status_banner.setText("Blender not found; opening with default app.")
            QDesktopServices.openUrl(QUrl.fromLocalFile(norm_path))
            return
        if ext == ".blend":
            cmd = [blender_exe, norm_path]
        else:
            if ext == ".obj":
                import_stmt = (
                    f"bpy.ops.wm.obj_import(filepath={norm_path!r}) "
                    f"if hasattr(bpy.ops.wm, 'obj_import') "
                    f"else bpy.ops.import_scene.obj(filepath={norm_path!r})"
                )
            elif ext in (".glb", ".gltf"):
                import_stmt = f"bpy.ops.import_scene.gltf(filepath={norm_path!r})"
            elif ext == ".stl":
                import_stmt = (
                    f"bpy.ops.wm.stl_import(filepath={norm_path!r}) "
                    f"if hasattr(bpy.ops.wm, 'stl_import') "
                    f"else bpy.ops.import_mesh.stl(filepath={norm_path!r})"
                )
            else:
                import_stmt = "pass"
            tmp_dir = os.path.join(os.path.dirname(MODELS_3D_DIR), ".blender_tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            helper_code = (
                "import bpy\n\n"
                "def _jarvis_import():\n"
                "    try:\n"
                "        bpy.ops.object.select_all(action='SELECT')\n"
                "        bpy.ops.object.delete(use_global=False)\n"
                f"        {import_stmt}\n"
                "        for area in bpy.context.screen.areas:\n"
                "            if area.type == 'VIEW_3D':\n"
                "                region = next(r for r in area.regions if r.type == 'WINDOW')\n"
                "                with bpy.context.temp_override(area=area, region=region):\n"
                "                    try:\n"
                "                        bpy.ops.view3d.view_all(center=False)\n"
                "                    except Exception:\n"
                "                        pass\n"
                "                break\n"
                "    except Exception as e:\n"
                "        print('JARVIS_IMPORT_ERR:', e)\n"
                "    return None\n\n"
                "bpy.app.timers.register(_jarvis_import, first_interval=0.2)\n"
            )
            fd, helper_path = tempfile.mkstemp(prefix="jarvis_blender_", suffix=".py", dir=tmp_dir)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(helper_code)
            cmd = [blender_exe, "--python", helper_path]
        try:
            subprocess.Popen(cmd)
            self.status_banner.setText(f"Launching Blender: {os.path.basename(norm_path)}")
        except Exception as exc:
            self.status_banner.setText(f"Blender launch failed ({exc}); opening default app.")
            QDesktopServices.openUrl(QUrl.fromLocalFile(norm_path))

    def _open_in_babylon_sandbox(self, file_path: str) -> None:
        QDesktopServices.openUrl(QUrl(self.SANDBOX_URL))
        self._reveal_in_explorer(file_path)
        self.status_banner.setText(
            f"Opened Babylon.js Sandbox and selected {os.path.basename(file_path)} in Explorer."
        )

    def _open_model(self, file_path: str) -> None:
        if self.launch_target == "babylon":
            self._open_in_babylon_sandbox(file_path)
        else:
            self._open_in_blender(file_path)

    def _clear_layout(self, layout: QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    @staticmethod
    def _format_size(num_bytes: int) -> str:
        if num_bytes < 1024:
            return f"{num_bytes} B"
        if num_bytes < 1024 * 1024:
            return f"{num_bytes / 1024:.1f} KB"
        return f"{num_bytes / (1024 * 1024):.1f} MB"

    def refresh_models(self) -> None:
        self._clear_layout(self.models_layout)
        model_files = []
        if os.path.isdir(MODELS_3D_DIR):
            for root, _dirs, files in os.walk(MODELS_3D_DIR):
                for fname in sorted(files):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in self.MODEL_EXTS:
                        model_files.append(os.path.join(root, fname))
        if not model_files:
            empty_label = QLabel("No 3D models found yet in Data/workspace/models.")
            empty_label.setStyleSheet("color: #7f9bb0; font-size: 13px;")
            self.models_layout.addWidget(empty_label)
        else:
            for m_path in model_files:
                rel_name = os.path.relpath(m_path, MODELS_3D_DIR)
                try:
                    size_str = self._format_size(os.path.getsize(m_path))
                except OSError:
                    size_str = ""
                card = QFrame()
                card.setProperty("class", "model-card")
                row = QHBoxLayout(card)
                row.setContentsMargins(12, 8, 12, 8)
                row.setSpacing(8)
                open_btn = QPushButton(f"[3D]  {rel_name}" + (f"  ({size_str})" if size_str else ""))
                open_btn.setStyleSheet(
                    "background: transparent; border: none; color: #f0fbff; "
                    "font-size: 12px; font-weight: 600; text-align: left;"
                )
                open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                open_btn.clicked.connect(lambda _checked=False, p=m_path: self._load_in_viewer(p))
                
                blender_btn = QPushButton("Blender")
                blender_btn.setProperty("class", "action-btn")
                blender_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                blender_btn.clicked.connect(lambda _checked=False, p=m_path: self._open_in_blender(p))
                
                babylon_btn = QPushButton("Babylon Sandbox")
                babylon_btn.setProperty("class", "action-btn")
                babylon_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                babylon_btn.clicked.connect(
                    lambda _checked=False, p=m_path: self._open_in_babylon_sandbox(p)
                )
                row.addWidget(open_btn, 1)
                row.addWidget(blender_btn)
                row.addWidget(babylon_btn)
                self.models_layout.addWidget(card)
        self.models_layout.addStretch(1)

    # ---- model history (the twin of chat history) --------------------

    def _create_registry(self):
        try:
            from Backend.Core.model_registry import ModelRegistry
            registry = ModelRegistry(MODELS_3D_DIR)
            registry.adopt_orphans()
            registry.mark_missing()
            return registry
        except Exception:
            logging.getLogger(__name__).exception("Model registry unavailable")
            return None

    def _history_placeholder_icon(self, entry: Dict[str, Any]) -> QIcon:
        from PyQt5.QtGui import QPainter, QPainterPath
        pixmap_obj = QPixmap(36, 36)
        pixmap_obj.fill(QColor(0, 0, 0, 0))
        label = str(entry.get("preset") or entry.get("name") or "?")[:1].upper()
        hue = sum(ord(c) for c in str(entry.get("name", ""))) % 360
        painter_color = QColor.fromHsl(hue, 140, 90)
        painter = QPainter(pixmap_obj)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(1, 1, 34, 34, 8, 8)
        painter.fillPath(path, painter_color)
        painter.setPen(QColor("#04121e"))
        painter.setFont(QFont("Segoe UI", 15, QFont.Bold))
        painter.drawText(pixmap_obj.rect(), Qt.AlignmentFlag.AlignCenter, label)
        painter.end()
        return QIcon(pixmap_obj)

    def _history_display_name(self, entry: Dict[str, Any]) -> str:
        if entry.get("source") == "workshop" and entry.get("preset"):
            version = self._registry.version_number(entry["id"]) if self._registry else 1
            return f"{str(entry['preset']).capitalize()} v{version}"
        return str(entry.get("name") or Path(str(entry.get("glb", ""))).stem or "model")

    def _history_row_label(self, entry: Dict[str, Any]) -> str:
        name = self._history_display_name(entry)
        when = str(entry.get("created", ""))
        when_short = when[11:16] if len(when) >= 16 else when
        bits = [name]
        if entry.get("missing"):
            bits.append("(file missing)")
        label = f"{bits[0]}  {bits[1] if len(bits) > 1 else ''}".rstrip()
        params = entry.get("params") or {}
        if params:
            summary = ", ".join(f"{k}={v}" for k, v in list(params.items())[:3])
            label += f"   ·  {summary}"
        if when_short:
            label += f"   ·  {when_short}"
        return label

    def _fill_history_tree(self, nodes: List[Dict[str, Any]], parent_item=None) -> None:
        for node in nodes:
            entry = node["entry"]
            if parent_item is None:
                item = QTreeWidgetItem(self.history_tree)
            else:
                item = QTreeWidgetItem(parent_item)
            thumbnail = str(entry.get("thumbnail") or "")
            icon = QIcon(thumbnail) if thumbnail and os.path.isfile(thumbnail) else self._history_placeholder_icon(entry)
            item.setIcon(0, icon)
            item.setText(0, self._history_row_label(entry))
            item.setToolTip(0, json.dumps(entry.get("params") or {}, indent=2) or entry.get("note", ""))
            item.setData(0, Qt.ItemDataRole.UserRole, entry["id"])
            if entry.get("missing"):
                item.setDisabled(True)
            if entry["id"] == self._active_history_id:
                item.setSelected(True)
            self._fill_history_tree(node.get("children") or [], item)

    def refresh_model_history(self, query: str = "") -> None:
        if not hasattr(self, "history_tree"):
            return
        if self._registry is None:
            return
        try:
            self._registry.reload()
            self._registry.mark_missing()
            self.history_tree.clear()
            if (query or "").strip():
                matches = self._registry.search(query)
                flat = [{"entry": e, "children": []} for e in matches]
                self._fill_history_tree(flat)
                self.history_tree.expandAll()
            else:
                self._fill_history_tree(self._registry.families())
        except Exception:
            logging.getLogger(__name__).exception("Could not refresh model history")

    def _on_history_search_changed(self, text: str) -> None:
        self.refresh_model_history(text)

    def _on_history_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        entry_id = item.data(0, Qt.ItemDataRole.UserRole)
        if entry_id:
            self._open_history_entry(entry_id)

    def _open_history_entry(self, entry_id: str) -> None:
        if self._registry is None:
            return
        entry = self._registry.get(entry_id)
        if entry is None:
            return
        glb_path = str(entry.get("glb", ""))
        if entry.get("missing") or not os.path.isfile(glb_path):
            self.status_banner.setText(f"'{self._history_display_name(entry)}' is in history but its file is gone from disk.")
            return
        self._active_history_id = entry_id
        self._load_in_viewer(glb_path)
        version = self._registry.version_number(entry_id)
        hint = ""
        if entry.get("source") == "workshop":
            hint = "  —  say \"make it …\" to build the next version from this one"
        self.status_banner.setText(
            f"Loaded from history: {self._history_display_name(entry)} (v{version}){hint}"
        )
        self.refresh_model_history(self.history_search.text() if hasattr(self, "history_search") else "")
        self._sync_sidebar_history()

    def load_most_recent_model(self) -> None:
        if getattr(self, "_active_history_id", None):
            return
        if getattr(self, "_registry", None) is None:
            return
        try:
            entries = self._registry.search("")
        except Exception:
            return
        if not entries:
            return
        self._open_history_entry(str(entries[0].get("id") or ""))

    def _on_new_build_clicked(self) -> None:
        self._active_history_id = None
        self.status_banner.setText("Fresh start: the next build becomes a new first version.")
        self.refresh_model_history(self.history_search.text() if hasattr(self, "history_search") else "")

    def _send_3d_prompt(self) -> None:
        text = self.prompt_input_3d.text().strip()
        if not text:
            return
        self.prompt_input_3d.clear()
        main_win = self.window()
        rt = getattr(main_win, "runtime", None)
        message_screen = getattr(main_win, "message_screen", None)
        chat_section = getattr(message_screen, "chat_section", None) if message_screen is not None else None
        if chat_section is not None and hasattr(chat_section, "addMessage"):
            try:
                chat_section.addMessage(message=f"You: {text}", role="user")
            except Exception:
                pass
        if rt is None or not callable(getattr(rt, "submit_input", None)):
            self.status_banner.setText("Runtime unavailable — start Jarvis normally first.")
            return
        self.send_button_3d.setEnabled(False)
        try:
            SetAssistantStatus("Thinking...")
        except Exception:
            pass
        active_sid = getattr(main_win, "active_session_id", None)

        def _worker():
            runtime_res = None
            try:
                try:
                    runtime_res = rt.submit_input(
                        text,
                        channel="gui",
                        modality="text",
                        sync_gui_files=True,
                        session_id=active_sid,
                    )
                except TypeError:
                    runtime_res = rt.submit_input(
                        text,
                        channel="gui",
                        modality="text",
                        sync_gui_files=True,
                    )
                dispatch_3d_turn_to_window(main_win, text, runtime_result=runtime_res)
            except Exception as exc:
                logging.getLogger(__name__).exception("3D screen prompt failed")
                error_text = str(exc)
                QTimer.singleShot(0, lambda: self.status_banner.setText(f"Build failed: {error_text}"))
            finally:
                if hasattr(main_win, "refresh_chat_history_sidebar"):
                    QTimer.singleShot(0, main_win.refresh_chat_history_sidebar)
                QTimer.singleShot(0, self._sync_sidebar_history)
                next_status = "Listening..." if GetMicrophoneStatus().lower() == "true" else "Ready"
                QTimer.singleShot(0, lambda: SetAssistantStatus(next_status))
                QTimer.singleShot(0, lambda: self.send_button_3d.setEnabled(True))

        threading.Thread(target=_worker, name="Jarvis3DScreenSubmit", daemon=True).start()

    def _sync_sidebar_history(self) -> None:
        main_win = self.window()
        if hasattr(main_win, "refresh_model_history_sidebar"):
            try:
                main_win.refresh_model_history_sidebar(
                    self.history_search.text() if hasattr(self, "history_search") else ""
                )
            except Exception:
                pass
        flyout = getattr(main_win, "models_flyout", None)
        if flyout is not None and flyout.isVisible():
            try:
                flyout.refresh()
            except Exception:
                pass

    def _handle_new_build_entry(self, registry_id: Optional[str], preset: Optional[str] = None) -> None:
        """A build just finished: maybe chain it to the model being edited."""
        if self._registry is None or not registry_id:
            return
        try:
            self._registry.reload()
            entry = self._registry.get(registry_id)
            if entry is None:
                self._registry.adopt_orphans()
                entry = self._registry.get(registry_id)
            if entry is None:
                return
            active = self._registry.get(self._active_history_id) if self._active_history_id else None
            if (
                active is not None
                and entry.get("preset")
                and active.get("preset") == entry.get("preset")
            ):
                self._registry.set_parent(entry["id"], active["id"])
            self._active_history_id = entry["id"]
            self.refresh_model_history(self.history_search.text() if hasattr(self, "history_search") else "")
            self._sync_sidebar_history()
        except Exception:
            logging.getLogger(__name__).exception("Could not record model version")

    def _attach_snapshot_thumbnail(self, out_path: str) -> None:
        if self._registry is None or not self._active_history_id:
            return
        try:
            self._registry.reload()
            self._registry.set_thumbnail(self._active_history_id, out_path)
            self.refresh_model_history(self.history_search.text() if hasattr(self, "history_search") else "")
            self._sync_sidebar_history()
        except Exception:
            logging.getLogger(__name__).exception("Could not attach thumbnail")


class ViewerDrawer(QFrame):
    """Floating panel that slides in over the right edge; chat stays visible."""

    SLIDE_MS = 220

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("viewerDrawer")
        self.setStyleSheet(
            "#viewerDrawer { background-color: #050a14;"
            " border: 1px solid rgba(125, 249, 255, 0.35);"
            " border-radius: 12px; }"
            "#viewerDrawerTitle { color: #f0fbff; font-size: 15px; font-weight: 700; }"
            "#viewerDrawerClose {"
            " background: rgba(255, 255, 255, 0.06); color: #b8d8eb;"
            " border: 1px solid rgba(125, 249, 255, 0.28); border-radius: 8px;"
            " padding: 4px 12px; font-size: 12px; font-weight: 600; }"
            "#viewerDrawerClose:hover { background: rgba(56, 232, 255, 0.22); color: #ffffff; }"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("3D Models")
        title.setObjectName("viewerDrawerTitle")
        self.close_btn = QPushButton("Close  ›")
        self.close_btn.setObjectName("viewerDrawerClose")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.close_drawer)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.close_btn)
        outer.addLayout(header)

        self.body_layout = QVBoxLayout()
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self.body_layout, 1)

        self._content: Optional[QWidget] = None
        self._anim: Optional[QPropertyAnimation] = None
        self.hide()

    def set_content(self, widget: QWidget) -> None:
        self._content = widget
        widget.setParent(self)
        self.body_layout.addWidget(widget)

    def _target_geometry(self):
        from PyQt5.QtCore import QRect
        parent = self.parentWidget()
        if parent is None:
            return QRect()
        width = max(520, min(int(parent.width() * 0.62), 940))
        height = parent.height() - 16
        return QRect(parent.width() - width - 8, 8, width, height)

    def _offscreen_geometry(self):
        target = self._target_geometry()
        from PyQt5.QtCore import QRect
        return QRect(target.x() + target.width() + 40, target.y(), target.width(), target.height())

    def _animate_to(self, geometry, then_hide: bool = False) -> None:
        self._anim = QPropertyAnimation(self, b"geometry", self)
        self._anim.setDuration(self.SLIDE_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.setStartValue(self.geometry())
        self._anim.setEndValue(geometry)
        if then_hide:
            self._anim.finished.connect(self.hide)
        self._anim.start()

    def open_drawer(self) -> None:
        if self.isVisible():
            self.raise_()
            return
        self.setGeometry(self._offscreen_geometry())
        self.show()
        self.raise_()
        self._animate_to(self._target_geometry())
        screen = self._content
        if screen is not None and hasattr(screen, "load_most_recent_model"):
            QTimer.singleShot(350, screen.load_most_recent_model)

    def close_drawer(self) -> None:
        if not self.isVisible():
            return
        self._animate_to(self._offscreen_geometry(), then_hide=True)

    def toggle(self) -> None:
        if self.isVisible():
            self.close_drawer()
        else:
            self.open_drawer()

    def reposition(self) -> None:
        running = self._anim is not None and self._anim.state() == QPropertyAnimation.State.Running
        if self.isVisible() and not running:
            self.setGeometry(self._target_geometry())



class ModelsFlyout(QFrame):
    """Floating '3D Library' flyout that pops out beside the sidebar."""

    def __init__(self, main_window):
        super().__init__(
            None,
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint,
        )
        self.main_window = main_window
        self.setObjectName("modelsFlyout")
        self.setFixedWidth(300)
        self.setStyleSheet(
            "#modelsFlyout { background-color: #0b111e;"
            " border: 1px solid rgba(125, 249, 255, 0.35);"
            " border-radius: 12px; }"
            "#modelsFlyoutTitle { color: #f0fbff; font-size: 14px; font-weight: 700; }"
            "#modelsFlyoutSearch { background: rgba(255,255,255,0.05); color: #f0fbff;"
            " border: 1px solid rgba(125, 249, 255, 0.22); border-radius: 8px;"
            " padding: 6px 10px; font-size: 12px; }"
            "#modelsFlyoutList { background: transparent; color: #f0fbff;"
            " border: none; font-size: 12px; }"
            "#modelsFlyoutList::item { height: 44px; border-radius: 8px; margin: 2px 4px;"
            " padding: 4px; }"
            "#modelsFlyoutList::item:selected { background: rgba(56, 232, 255, 0.24);"
            " color: #ffffff; }"
            "#modelsFlyoutList::item:hover { background: rgba(56, 232, 255, 0.10); }"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        title = QLabel("3D Library")
        title.setObjectName("modelsFlyoutTitle")
        outer.addWidget(title)

        self.search = QLineEdit()
        self.search.setObjectName("modelsFlyoutSearch")
        self.search.setPlaceholderText("Search models...")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._on_search)
        outer.addWidget(self.search)

        self.list = QListWidget()
        self.list.setObjectName("modelsFlyoutList")
        self.list.setIconSize(QSize(38, 38))
        self.list.itemClicked.connect(self._on_item_clicked)
        outer.addWidget(self.list, 1)

        self._rows: List[Dict[str, Any]] = []
        self.refresh()

    def refresh(self, query: str = "") -> None:
        matches = []
        if hasattr(self.main_window, "search_model_history"):
            try:
                matches = self.main_window.search_model_history(query)
            except Exception:
                matches = []
        self._rows = matches
        self.list.clear()
        screen = getattr(self.main_window, "models_3d_screen", None)
        if not matches:
            empty = QListWidgetItem('No models yet. Say "build me a cabin".')
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list.addItem(empty)
            return
        for entry in matches:
            label = str(entry.get("title") or entry.get("id") or "Model")
            bits = [b for b in (str(entry.get("snippet") or ""), str(entry.get("when") or "")) if b]
            if bits:
                label += "\n" + "  \u00b7  ".join(bits)
            item = QListWidgetItem(label)
            thumb = str(entry.get("thumbnail") or "")
            thumb_path = thumb.replace("file:///", "").replace("file://", "")
            icon = QIcon(thumb) if thumb_path and os.path.isfile(thumb_path) else None
            if icon is None and screen is not None and hasattr(screen, "_history_placeholder_icon"):
                try:
                    icon = screen._history_placeholder_icon(
                        {"name": str(entry.get("title") or "M"), "preset": ""}
                    )
                except Exception:
                    icon = None
            if icon is not None:
                item.setIcon(icon)
            if entry.get("missing"):
                item.setDisabled(True)
            item.setData(Qt.ItemDataRole.UserRole, str(entry.get("id") or ""))
            self.list.addItem(item)

    def _on_search(self, text: str) -> None:
        self.refresh(text)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        entry_id = item.data(Qt.ItemDataRole.UserRole)
        self.close()
        if entry_id and hasattr(self.main_window, "open_history_model"):
            self.main_window.open_history_model(entry_id)

    def toggle(self) -> None:
        if self.isVisible():
            self.close()
            return
        self.search.clear()
        self.refresh()
        self._reposition()
        self.show()
        self.raise_()

    def _reposition(self) -> None:
        from PyQt5.QtCore import QPoint
        sidebar = getattr(self.main_window, "left_sidebar", None)
        if sidebar is None:
            return
        top_left = sidebar.mapToGlobal(QPoint(0, 0))
        x = top_left.x() + sidebar.width() + 6
        y = top_left.y() + 90
        height = min(460, max(240, self.main_window.height() - 160))
        self.setFixedHeight(height)
        self.move(x, y)


class DesktopBridge(QObject):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window

    @pyqtSlot(int)
    def changeScreen(self, index):
        if index == 3 and hasattr(self.main_window, "models_3d_screen"):
            screen = self.main_window.models_3d_screen
            if hasattr(screen, "load_most_recent_model"):
                QTimer.singleShot(350, screen.load_most_recent_model)
        if 0 <= index < self.main_window.stacked_widget.count():
            self.main_window.stacked_widget.setCurrentIndex(index)
            if hasattr(self.main_window, "set_turn_source"):
                self.main_window.set_turn_source(None)

    @pyqtSlot(bool)
    def setSidebarExpanded(self, expanded):
        if hasattr(self.main_window, "set_sidebar_expanded"):
            self.main_window.set_sidebar_expanded(bool(expanded))

    @pyqtSlot()
    def newChat(self):
        if hasattr(self.main_window, "new_chat"):
            self.main_window.new_chat()

    @pyqtSlot(str)
    def searchChats(self, query: str):
        matches = []
        if hasattr(self.main_window, "search_chat_history"):
            matches = self.main_window.search_chat_history(query)
        payload = json.dumps(matches)
        js_code = f"if (typeof renderSearchResults === 'function') {{ renderSearchResults({json.dumps(payload)}); }}"
        if hasattr(self.main_window, "left_sidebar") and self.main_window.left_sidebar is not None:
            self.main_window.left_sidebar.page().runJavaScript(js_code)

    @pyqtSlot(str, str)
    def openHistoryChat(self, session_id: str, transcript: str = ""):
        if hasattr(self.main_window, "open_history_chat"):
            self.main_window.open_history_chat(session_id=session_id, transcript=transcript)

    @pyqtSlot(str)
    def searchModels(self, query: str):
        matches = []
        if hasattr(self.main_window, "search_model_history"):
            matches = self.main_window.search_model_history(query)
        payload = json.dumps(matches)
        js_code = f"if (typeof renderModelsList === 'function') {{ renderModelsList({json.dumps(payload)}); }}"
        if hasattr(self.main_window, "left_sidebar") and self.main_window.left_sidebar is not None:
            self.main_window.left_sidebar.page().runJavaScript(js_code)

    @pyqtSlot(str)
    def openHistoryModel(self, entry_id: str):
        if hasattr(self.main_window, "open_history_model"):
            self.main_window.open_history_model(entry_id)

    @pyqtSlot()
    def toggleModelsFlyout(self):
        if hasattr(self.main_window, "toggle_models_flyout"):
            self.main_window.toggle_models_flyout()

    @pyqtSlot()
    def minimizeApp(self):
        self.main_window.showMinimized()

    @pyqtSlot()
    def maximizeApp(self):
        if self.main_window.isMaximized():
            self.main_window.showNormal()
        else:
            self.main_window.showMaximized()

    @pyqtSlot()
    def closeApp(self):
        self.main_window.close()

class HTMLNavbarWidget(QWebEngineView):
    SIDEBAR_OPEN_WIDTH = 256
    SIDEBAR_CLOSED_WIDTH = 56

    def __init__(self, main_window):
        super().__init__()
        self.setFixedWidth(self.SIDEBAR_OPEN_WIDTH)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy(), self.sizePolicy().verticalPolicy())
        self.setStyleSheet("background: transparent; border: none;")
        self.page().setBackgroundColor(Qt.GlobalColor.transparent)
        self.channel = QWebChannel()
        self.bridge = DesktopBridge(main_window)
        self.channel.registerObject("pyBridge", self.bridge)
        self.page().setWebChannel(self.channel)
        html_path = os.path.abspath(
            os.path.join(current_dir, "Frontend", "HTML", "index.html")
        )
        self.setUrl(QUrl.fromLocalFile(html_path))
        self.loadFinished.connect(
            lambda ok: QTimer.singleShot(100, main_window.refresh_chat_history_sidebar)
            if ok and hasattr(main_window, "refresh_chat_history_sidebar")
            else None
        )

    def set_expanded(self, expanded: bool) -> None:
        self.setFixedWidth(self.SIDEBAR_OPEN_WIDTH if expanded else self.SIDEBAR_CLOSED_WIDTH)

class RightTopBar(QWidget):
    def __init__(self, bridge: DesktopBridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self.setFixedHeight(44)
        self.setStyleSheet("""
        RightTopBar {
        background-color: #060b16;
        border-bottom: 1px solid rgba(125, 249, 255, 0.14);
        }
        QPushButton.win-btn {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.16);
        background-color: rgba(255, 255, 255, 0.05);
        color: #f0fbff;
        }
        QPushButton.win-btn:hover {
        background-color: rgba(56, 232, 255, 0.18);
        border-color: rgba(125, 249, 255, 0.45);
        }
        QPushButton.win-close:hover {
        background-color: #c61a16;
        border-color: #ff9e96;
        color: #ffffff;
        }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(8)
        layout.addStretch(1)

        self.min_btn = QPushButton()
        self.min_btn.setObjectName("minimizeBtn")
        self.min_btn.setProperty("class", "win-btn")
        self.min_btn.setToolTip("Minimize")
        self.min_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.min_btn.setIcon(self._make_icon(
            '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M6 12h12" stroke="#f0fbff" stroke-width="2.2" stroke-linecap="round"/>'
            '</svg>'
        ))
        self.min_btn.setIconSize(QSize(14, 14))
        self.min_btn.clicked.connect(self.bridge.minimizeApp)

        self.max_btn = QPushButton()
        self.max_btn.setObjectName("maximizeBtn")
        self.max_btn.setProperty("class", "win-btn")
        self.max_btn.setToolTip("Maximize / Restore")
        self.max_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.max_btn.setIcon(self._make_icon(
            '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
            '<rect x="6.5" y="6.5" width="11" height="11" rx="2.5" '
            'stroke="#f0fbff" stroke-width="2" fill="none"/>'
            '</svg>'
        ))
        self.max_btn.setIconSize(QSize(14, 14))
        self.max_btn.clicked.connect(self.bridge.maximizeApp)

        self.close_btn = QPushButton()
        self.close_btn.setObjectName("closeBtn")
        self.close_btn.setProperty("class", "win-btn win-close")
        self.close_btn.setToolTip("Close")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.setIcon(self._make_icon(
            '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M7.5 7.5l9 9M16.5 7.5l-9 9" stroke="#f0fbff" '
            'stroke-width="2.2" stroke-linecap="round"/>'
            '</svg>'
        ))
        self.close_btn.setIconSize(QSize(14, 14))
        self.close_btn.clicked.connect(self.bridge.closeApp)

        layout.addWidget(self.min_btn)
        layout.addWidget(self.max_btn)
        layout.addWidget(self.close_btn)

    @staticmethod
    def _make_icon(svg_markup: str) -> QIcon:
        pixmap = QPixmap()
        pixmap.loadFromData(svg_markup.encode("utf-8"), "SVG")
        return QIcon(pixmap)

class MainWindow(QMainWindow):
    def __init__(self, runtime=None):
        super().__init__()
        self.runtime = runtime
        self.voice_bridge = None
        self.active_session_id = f"gui_{int(time.time())}"
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.initUI(runtime=self.runtime)

        init_global_status_bar(
            self,
            GetAssistantStatus,
            interval_ms=400,
            get_mic_fn=GetMicrophoneStatus,
        )

        if self.runtime is not None:
            try:
                self.runtime.start_background_services(enable_triage_loop=True)
            except Exception:
                pass
            try:
                def _listen_for_voice() -> str:
                    if ASSISTANT_SPEAKING.is_set():
                        time.sleep(0.5)
                        return ""
                    bridge = getattr(self, "voice_bridge", None)
                    if bridge is None or not getattr(bridge, "_mic_is_enabled", lambda: False)():
                        return ""
                    transcript = stt.listen_for_bridge(
                        is_active_fn=lambda: (
                            getattr(self, "voice_bridge", None) is not None
                            and getattr(self.voice_bridge, "_mic_is_enabled", lambda: False)()
                            and not ASSISTANT_SPEAKING.is_set()
                        ),
                        input_device=1,
                        max_seconds=5.0,
                        gain=1.5,
                        model_size="tiny.en",
                        device="cpu",
                        compute_type="int8",
                    )
                    return "" if ASSISTANT_SPEAKING.is_set() else transcript

                self.voice_bridge = MicVoiceBridge(
                    runtime=runtime,
                    speech_fn=_listen_for_voice,
                    on_runtime_result=lambda transcript, runtime_res: dispatch_3d_turn_to_window(
                        self, text=transcript, runtime_result=runtime_res
                    ),
                    session_provider=lambda: getattr(self, "active_session_id", "default"),
                )
                self.runtime.voice_bridge = self.voice_bridge
                self.voice_bridge.start()
            except Exception:
                self.voice_bridge = None

    def set_turn_source(self, source: str) -> None:
        if hasattr(self, "status_strip") and self.status_strip is not None:
            self.status_strip.set_source(source)

    def set_runtime(self, runtime) -> None:
        self.runtime = runtime
        if hasattr(self, "message_screen") and self.message_screen is not None:
            self.message_screen.set_runtime(runtime)

    def set_sidebar_expanded(self, expanded: bool) -> None:
        if hasattr(self, "left_sidebar") and self.left_sidebar is not None:
            self.left_sidebar.set_expanded(expanded)

    def open_history_chat(self, session_id: str = "", transcript: str = "") -> None:
        if session_id:
            self.active_session_id = session_id
        if hasattr(self, "message_screen") and self.message_screen is not None:
            self.message_screen.clear_chat()
            if transcript:
                prev_assistant_line = None
                for line in transcript.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    role = "user" if line.lower().startswith(("you:", "user:")) else "assistant"
                    if role == "assistant":
                        if line == prev_assistant_line:
                            continue
                        prev_assistant_line = line
                    else:
                        prev_assistant_line = None
                    self.message_screen.chat_section.addMessage(message=line, role=role)
        if hasattr(self, "stacked_widget") and self.stacked_widget is not None:
            self.stacked_widget.setCurrentIndex(1)

    def search_chat_history(self, query: str) -> list:
        store = getattr(self.runtime, "store", None) if self.runtime is not None else None
        if store is not None and callable(getattr(store, "list_chat_sessions", None)):
            try:
                rows = store.list_chat_sessions(limit=40, query=query)
                if isinstance(rows, list):
                    return rows[:25]
            except Exception:
                pass

        q = (query or "").strip().lower()
        sessions = {}
        if store is not None:
            for fn_name in ("get_recent_interactions", "list_interactions", "get_interactions"):
                fn = getattr(store, fn_name, None)
                if callable(fn):
                    try:
                        rows = fn(limit=200)
                        for r in rows or []:
                            sid = str(r.get("session_id") or r.get("session") or "default")
                            role = str(r.get("role") or "assistant")
                            content = str(r.get("content") or r.get("message") or "").strip()
                            if not content:
                                continue
                            prefix = "You: " if role.lower() in ("user", "you") else f"{Assistantname}: "
                            sessions.setdefault(sid, []).append(f"{prefix}{content}")
                    except Exception:
                        pass
                    break

        chat_log_path = TempDirectoryPath("ChatLog.json")
        if not sessions and os.path.exists(chat_log_path):
            try:
                with open(chat_log_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list):
                    for idx, entry in enumerate(raw):
                        if isinstance(entry, dict):
                            sid = str(entry.get("session_id") or f"chat_{idx + 1}")
                            role = str(entry.get("role") or "assistant")
                            content = str(entry.get("content") or entry.get("message") or "").strip()
                            if content:
                                prefix = "You: " if role.lower() in ("user", "you") else f"{Assistantname}: "
                                sessions.setdefault(sid, []).append(f"{prefix}{content}")
            except Exception:
                pass

        results = []
        for sid, lines in sessions.items():
            transcript = "\n".join(lines)
            if not q or q in transcript.lower() or q in sid.lower():
                first_line = lines[0] if lines else sid
                snippet = next((ln for ln in lines if q and q in ln.lower()), lines[-1] if lines else "")
                results.append({
                    "session_id": sid,
                    "title": first_line[:48],
                    "snippet": snippet[:72],
                    "transcript": transcript,
                })
        return results[:15]

    def new_chat(self) -> None:
        self.active_session_id = f"gui_{int(time.time())}"
        if self.runtime is not None:
            for method_name in ("new_session", "start_new_session", "reset_session"):
                fn = getattr(self.runtime, method_name, None)
                if callable(fn):
                    try:
                        try:
                            fn(self.active_session_id)
                        except TypeError:
                            fn()
                    except Exception:
                        pass
                    break
        if hasattr(self, "message_screen") and self.message_screen is not None:
            self.message_screen.clear_chat()
        if hasattr(self, "stacked_widget") and self.stacked_widget is not None:
            self.stacked_widget.setCurrentIndex(1)
        if hasattr(self, "set_turn_source"):
            self.set_turn_source(None)
        self.refresh_chat_history_sidebar()

    def refresh_chat_history_sidebar(self, query: str = "") -> None:
        if not hasattr(self, "left_sidebar") or self.left_sidebar is None:
            return
        matches = self.search_chat_history(query) if hasattr(self, "search_chat_history") else []
        payload = json.dumps(matches)
        js_code = (
            f"if (typeof renderHistoryList === 'function') {{ "
            f"renderHistoryList({json.dumps(payload)}); }}"
        )
        try:
            self.left_sidebar.page().runJavaScript(js_code)
        except Exception:
            pass

    def search_model_history(self, query: str = "") -> list:
        screen = getattr(self, "models_3d_screen", None)
        registry = getattr(screen, "_registry", None)
        if screen is None or registry is None:
            return []
        try:
            registry.reload()
            registry.mark_missing()
            entries = registry.search(query)[:20]
            rows = []
            for e in entries:
                try:
                    name = screen._history_display_name(e)
                except Exception:
                    name = str(e.get("name") or e.get("id") or "Model")
                if e.get("missing"):
                    name += "  (file missing)"
                thumbnail = ""
                thumb_path = str(e.get("thumbnail") or "")
                if thumb_path and os.path.isfile(thumb_path):
                    try:
                        thumbnail = Path(thumb_path).resolve().as_uri()
                    except Exception:
                        thumbnail = ""
                params = e.get("params") or {}
                snippet = ", ".join(f"{k}={v}" for k, v in list(params.items())[:3])
                rows.append({
                    "id": str(e.get("id") or ""),
                    "title": name,
                    "snippet": snippet,
                    "when": str(e.get("created") or "")[:16].replace("T", " "),
                    "thumbnail": thumbnail,
                    "active": getattr(screen, "_active_history_id", None) == e.get("id"),
                })
            return rows
        except Exception:
            logging.getLogger(__name__).exception("Could not read model history for sidebar")
            return []

    def refresh_model_history_sidebar(self, query: str = "") -> None:
        if not hasattr(self, "left_sidebar") or self.left_sidebar is None:
            return
        payload = json.dumps(self.search_model_history(query))
        js_code = (
            f"if (typeof renderModelsList === 'function') {{ "
            f"renderModelsList({json.dumps(payload)}); }}"
        )
        try:
            self.left_sidebar.page().runJavaScript(js_code)
        except Exception:
            pass

    def open_history_model(self, entry_id: str) -> None:
        screen = getattr(self, "models_3d_screen", None)
        if screen is None or not entry_id:
            return
        screen._open_history_entry(entry_id)
        if hasattr(self, "stacked_widget") and self.stacked_widget is not None:
            self.stacked_widget.setCurrentIndex(3)

    def initUI(self, runtime=None):
        screen = QApplication.primaryScreen()
        screen_geometry = screen.geometry() if screen else None
        screen_width = screen_geometry.width() if screen_geometry else 1000
        screen_height = screen_geometry.height() if screen_geometry else 700
        self.resize(1000, 700)
        self.move(int((screen_width - 1000) / 2), int((screen_height - 700) / 2))

        central_widget = QWidget(self)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.left_sidebar = HTMLNavbarWidget(self)
        right_pane = QWidget(self)
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        self.right_layout = right_layout

        self.right_top_bar = RightTopBar(bridge=self.left_sidebar.bridge, parent=right_pane)
        self.stacked_widget = QStackedWidget(right_pane)

        self.initial_screen = InitialScreen(parent=self)
        self.message_screen = MessageScreen(parent=self, runtime=runtime)
        self.library_screen = LibraryScreen(parent=self)
        self.models_3d_screen = Models3DScreen(parent=self)


        self.stacked_widget.addWidget(self.initial_screen)
        self.stacked_widget.addWidget(self.message_screen)
        self.stacked_widget.addWidget(self.library_screen)
        self.stacked_widget.addWidget(self.models_3d_screen)
        self.stacked_widget.setCurrentIndex(0)

        right_layout.addWidget(self.right_top_bar)
        right_layout.addWidget(self.stacked_widget, 1)
        main_layout.addWidget(self.left_sidebar)
        main_layout.addWidget(right_pane, 1)
        self.setCentralWidget(central_widget)
        self.setStyleSheet("background-color: black;")

        QTimer.singleShot(450, self.refresh_chat_history_sidebar)
        QTimer.singleShot(650, self.refresh_model_history_sidebar)

    def toggle_viewer_drawer(self) -> None:
        drawer = getattr(self, "viewer_drawer", None)
        if drawer is not None:
            drawer.toggle()

    def toggle_models_flyout(self) -> None:
        flyout = getattr(self, "models_flyout", None)
        if flyout is None:
            self.models_flyout = ModelsFlyout(self)
            flyout = self.models_flyout
        flyout.toggle()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        drawer = getattr(self, "viewer_drawer", None)
        if drawer is not None:
            drawer.reposition()

    def closeEvent(self, event):
        if getattr(self, "voice_bridge", None):
            try:
                self.voice_bridge.stop()
            except Exception:
                pass
        models_screen = getattr(self, "models_3d_screen", None)
        if models_screen is not None:
            models_screen.stop_viewer_server()
        if getattr(self, "runtime", None):
            try:
                self.runtime.stop_background_services()
            except Exception:
                pass
        super().closeEvent(event)

def GraphicalUserInterface(runtime=None):
    app = QApplication.instance() or QApplication(sys.argv)
    if runtime is None:
        runtime = create_jarvis_runtime(start_services=False)
    window = MainWindow(runtime=runtime)
    window.show()
    return app.exec_()

if __name__ == "__main__":
    sys.exit(GraphicalUserInterface())
