import os
import threading
import time
from typing import Any, Callable, Optional

from Backend.Core.runtime import JarvisRuntime


class MicVoiceBridge:
    """Watches Frontend/Files/Mic.data and routes recognized speech to JarvisRuntime."""

    def __init__(
        self,
        runtime: JarvisRuntime,
        speech_fn: Optional[Callable[[], str]] = None,
        speak_fn: Optional[Callable[[str], Any]] = None,
        mic_file_path: Optional[str] = None,
        status_file_path: Optional[str] = None,
        poll_interval: float = 0.25,
        on_transcript: Optional[Callable[[str], None]] = None,
        on_runtime_result: Optional[Callable[[str, Any], None]] = None,
        session_provider: Optional[Callable[[], str]] = None,
    ):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        files_dir = os.path.join(base_dir, "Frontend", "Files")
        self.runtime = runtime
        self.speech_fn = speech_fn
        self.speak_fn = speak_fn
        self.mic_file_path = mic_file_path or os.path.join(files_dir, "Mic.data")
        self.status_file_path = status_file_path or os.path.join(files_dir, "Status.data")
        self.poll_interval = poll_interval
        self.on_transcript = on_transcript
        self.on_runtime_result = on_runtime_result
        self.session_provider = session_provider
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_status: Optional[str] = None

    def _set_status(self, text: str) -> None:
        if text == self._last_status:
            return
        os.makedirs(os.path.dirname(self.status_file_path), exist_ok=True)
        with open(self.status_file_path, "w", encoding="utf-8") as f:
            f.write(text)
        self._last_status = text

    def _mic_is_enabled(self) -> bool:
        try:
            with open(self.mic_file_path, "r", encoding="utf-8") as f:
                return f.read().strip().lower() == "true"
        except FileNotFoundError:
            return False

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._mic_is_enabled():
                self._set_status("Ready")
                time.sleep(self.poll_interval)
                continue

            if not self.speech_fn:
                self._set_status("Ready")
                time.sleep(self.poll_interval)
                continue

            self._set_status("Listening...")
            listen_started = time.perf_counter()
            try:
                transcript = (self.speech_fn() or "").strip()
                print(
                    f"[TIMING] voice stt_capture={time.perf_counter() - listen_started:.2f}s "
                    f"transcript={'yes' if transcript else 'empty'}",
                    flush=True,
                )
            except Exception as exc:
                self._set_status(f"Mic error: {exc}")
                time.sleep(self.poll_interval)
                continue

            if self._stop_event.is_set():
                break

            if transcript and self._mic_is_enabled():
                self._set_status("Thinking...")
                turn_started = time.perf_counter()
                if self.on_transcript is not None:
                    callback_started = time.perf_counter()
                    self.on_transcript(transcript)
                    print(
                        f"[TIMING] voice on_transcript="
                        f"{time.perf_counter() - callback_started:.2f}s",
                        flush=True,
                    )
                submit_started = time.perf_counter()
                session_id = "default"
                if callable(self.session_provider):
                    try:
                        session_id = str(self.session_provider() or "default")
                    except Exception:
                        session_id = "default"
                runtime_res = self.runtime.submit_input(
                    transcript,
                    channel="voice",
                    modality="voice",
                    session_id=session_id,
                    sync_gui_files=True,
                )
                print(
                    f"[TIMING] voice submit_input="
                    f"{time.perf_counter() - submit_started:.2f}s",
                    flush=True,
                )
                if self.on_runtime_result is not None:
                    callback_started = time.perf_counter()
                    self.on_runtime_result(transcript, runtime_res)
                    print(
                        f"[TIMING] voice on_runtime_result="
                        f"{time.perf_counter() - callback_started:.2f}s",
                        flush=True,
                    )
                print(
                    f"[TIMING] voice runtime_turn={time.perf_counter() - turn_started:.2f}s",
                    flush=True,
                )

                reply_text = ""
                if isinstance(runtime_res, dict):
                    reply_text = str(runtime_res.get("response") or runtime_res.get("reply") or runtime_res.get("text") or "").strip()
                elif isinstance(runtime_res, str):
                    reply_text = runtime_res.strip()
                elif runtime_res is not None:
                    reply_text = str(getattr(runtime_res, "response", "") or getattr(runtime_res, "reply", "") or "").strip()

                if reply_text and self.speak_fn is not None and not self._stop_event.is_set():
                    self._set_status("Speaking...")
                    try:
                        tts_started = time.perf_counter()
                        self.speak_fn(reply_text)
                        print(
                            f"[TIMING] voice tts={time.perf_counter() - tts_started:.2f}s",
                            flush=True,
                        )
                    except Exception as exc:
                        self._set_status(f"TTS error: {exc}")

                if self._mic_is_enabled() and not self._stop_event.is_set():
                    self._set_status("Listening...")

            time.sleep(0.1)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        existing = getattr(self.runtime, "voice_bridge", None)
        if existing is not None and existing is not self and hasattr(existing, "stop"):
            try:
                existing.stop()
            except Exception:
                pass
        self.runtime.voice_bridge = self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="JarvisMicBridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)