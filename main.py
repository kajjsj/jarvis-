import atexit
import hashlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_ASSISTANT_NAME = os.environ.get("AssistantName", "Jarvis")

SHUTDOWN_EVENT = threading.Event()
_TTS_LOCK = threading.Lock()
_LAST_SPOKEN_SIG: Optional[str] = None
_LAST_SPOKEN_AT: float = 0.0


def request_shutdown() -> None:
    """Signals all background TTS and voice tasks to stop immediately."""
    SHUTDOWN_EVENT.set()


atexit.register(request_shutdown)


def _normalize_speech_text(text: str, assistant_name: str = DEFAULT_ASSISTANT_NAME) -> str:
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return ""
    prefix = f"{assistant_name.lower()}:"
    if clean.lower().startswith(prefix):
        clean = clean.split(":", 1)[1].strip()
    return clean


def speak_deduped(
    text: str,
    speak_fn: Optional[Callable[[str], object]] = None,
    assistant_name: str = DEFAULT_ASSISTANT_NAME,
    cooldown_sec: float = 8.0,
) -> bool:
    """Dispatches speech once per reply unless shutdown has been requested."""
    global _LAST_SPOKEN_SIG, _LAST_SPOKEN_AT

    if SHUTDOWN_EVENT.is_set():
        return False

    clean = _normalize_speech_text(text, assistant_name=assistant_name)
    if not clean:
        return False

    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    now = time.monotonic()

    with _TTS_LOCK:
        if SHUTDOWN_EVENT.is_set():
            return False
        if _LAST_SPOKEN_SIG == digest and (now - _LAST_SPOKEN_AT) < cooldown_sec:
            return False
        _LAST_SPOKEN_SIG = digest
        _LAST_SPOKEN_AT = now

    fn = speak_fn
    if not callable(fn):
        try:
            from Backend.TextToSpeech import TextToSpeech as imported_tts
            fn = imported_tts if callable(imported_tts) else None
        except Exception:
            fn = None

    if not callable(fn) or SHUTDOWN_EVENT.is_set():
        return False

    def _worker() -> None:
        if SHUTDOWN_EVENT.is_set():
            return
        from Backend.Core.voice_state import begin_assistant_speech, end_assistant_speech

        begin_assistant_speech()
        try:
            fn(clean)
        except Exception:
            pass
        finally:
            end_assistant_speech()

    threading.Thread(target=_worker, name="JarvisDedupTTS", daemon=True).start()
    return True


def speak_all_assistant_replies(
    text: str,
    speak_fn: Optional[Callable[[str], object]] = None,
    assistant_name: str = DEFAULT_ASSISTANT_NAME,
    cooldown_sec: float = 8.0,
) -> bool:
    """Compatibility wrapper routing assistant replies through speak_deduped."""
    return speak_deduped(
        text=text,
        speak_fn=speak_fn,
        assistant_name=assistant_name,
        cooldown_sec=cooldown_sec,
    )


def _prepare_environment() -> None:
    """Ensures the project root is in sys.path and sets the working directory."""
    root_str = str(ROOT_DIR)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    os.chdir(ROOT_DIR)


def _load_gui_runner() -> Tuple[str, Callable[..., Any]]:
    """Searches for the primary GUI entrypoint across known module paths."""
    search_paths = (
        ("Frontend.GUI", "GraphicalUserInterface"),
        ("GUI_2", "GraphicalUserInterface"),
        ("GUI_2", "main"),
        ("GUI", "GraphicalUserInterface"),
    )
    for module_name, attr_name in search_paths:
        try:
            module = __import__(module_name, fromlist=[attr_name])
            target = getattr(module, attr_name, None)
            if callable(target):
                return module_name, target
        except ImportError:
            continue
    raise ImportError("No GUI entry point found in Frontend.GUI, GUI_2, or GUI.")


def main() -> None:
    _startup_t0 = time.perf_counter()
    _prepare_environment()
    module_name, runner = _load_gui_runner()
    print(f"[STARTUP] gui_module_import={time.perf_counter() - _startup_t0:.2f}s", flush=True)

    # Manage JarvisRuntime lifecycle for primary PyQt5 GUI entrypoints
    if module_name in ("GUI_2", "Frontend.GUI") and getattr(runner, "__name__", "") == "GraphicalUserInterface":
        from PyQt5.QtWidgets import QApplication
        from Backend.Core.bootstrap import create_jarvis_runtime

        app = QApplication.instance() or QApplication(sys.argv)

        # Initialize the core backend runtime (without auto-starting services before window setup)
        _runtime_t0 = time.perf_counter()
        runtime = create_jarvis_runtime(start_services=False)
        print(f"[STARTUP] runtime_creation={time.perf_counter() - _runtime_t0:.2f}s (llm router, stores, langgraph)", flush=True)

        # Check if runner accepts a 'runtime' parameter
        code_obj = getattr(runner, "__code__", None)
        accepts_runtime = code_obj is not None and "runtime" in code_obj.co_varnames

        voice_bridge = None
        bridge_holder: dict[str, Any] = {}
        gui_exit_code = 0

        def _is_mic_active() -> bool:
            vb = bridge_holder.get("bridge")
            if vb is not None and hasattr(vb, "_mic_is_enabled"):
                return bool(vb._mic_is_enabled())
            return True

        try:
            import Backend.SpeechToText as stt
            from Backend.Core.voice_bridge import MicVoiceBridge

            try:
                from Backend.TextToSpeech import TextToSpeech as raw_tts
            except Exception:
                raw_tts = None

            def _bridge_speak_fn(spoken_text: str) -> bool:
                return speak_deduped(
                    text=spoken_text,
                    speak_fn=raw_tts,
                    assistant_name=DEFAULT_ASSISTANT_NAME,
                )

            # 1. Initialize and start the Voice Bridge BEFORE launching the blocking GUI
            voice_bridge = MicVoiceBridge(
                runtime=runtime,
                speech_fn=lambda: stt.listen_for_bridge(
                    is_active_fn=_is_mic_active,
                    input_device=1,
                    max_seconds=15.0,
                    gain=1.5,
                    model_size="base.en",
                    device="cpu",
                    compute_type="int8",
                ),
                speak_fn=_bridge_speak_fn if callable(raw_tts) else None,
            )
            bridge_holder["bridge"] = voice_bridge
            voice_bridge.start()
            print(f"[STARTUP] voice_bridge_start={time.perf_counter() - _startup_t0:.2f}s", flush=True)
            runtime.voice_bridge = voice_bridge

            # 2. Launch the GUI (This blocks on app.exec_() until the window is closed)
            print(f"[STARTUP] pre_gui_total={time.perf_counter() - _startup_t0:.2f}s (window opens next)", flush=True)
            if accepts_runtime:
                exit_code = runner(runtime=runtime)
            else:
                exit_code = runner()

            if isinstance(exit_code, int):
                gui_exit_code = exit_code

        finally:
            if voice_bridge is not None and hasattr(voice_bridge, "stop"):
                voice_bridge.stop()

            stop_fn = getattr(runtime, "stop_background_services", None)
            if callable(stop_fn):
                stop_fn()

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(gui_exit_code)

    # Fallback if a non-GraphicalUserInterface entrypoint was matched
    exit_code = runner()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code if isinstance(exit_code, int) else 0)


if __name__ == "__main__":
    main()
