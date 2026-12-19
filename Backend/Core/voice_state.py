"""Shared voice state used to avoid recording Jarvis's own TTS output."""

import threading


ASSISTANT_SPEAKING = threading.Event()
_SPEECH_LOCK = threading.Lock()
_SPEECH_COUNT = 0


def begin_assistant_speech() -> None:
    global _SPEECH_COUNT
    with _SPEECH_LOCK:
        _SPEECH_COUNT += 1
        ASSISTANT_SPEAKING.set()


def end_assistant_speech() -> None:
    global _SPEECH_COUNT
    with _SPEECH_LOCK:
        _SPEECH_COUNT = max(0, _SPEECH_COUNT - 1)
        if _SPEECH_COUNT == 0:
            ASSISTANT_SPEAKING.clear()
