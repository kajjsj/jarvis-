import asyncio
import base64
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Optional

import edge_tts
import pygame
from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "Data"
DEFAULT_AUDIO_PATH = DATA_DIR / "speech.mp3"

env_vars = dotenv_values(ROOT_DIR / ".env")
AssistantVoice = env_vars.get("AssistantVoice", "en-CA-LiamNeural")

_SPEAK_LOCK = threading.Lock()


async def _synthesize_edge_mp3(text: str, out_path: Path, voice: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(text, voice, pitch="+1Hz", rate="-1%")
    await communicate.save(str(out_path))


def _play_mp3_with_pygame(audio_path: Path, should_continue: Callable[[], bool]) -> bool:
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        return False
    pygame.mixer.init()
    try:
        pygame.mixer.music.load(str(audio_path))
        pygame.mixer.music.play()
        clock = pygame.time.Clock()
        while pygame.mixer.music.get_busy():
            if not should_continue():
                pygame.mixer.music.stop()
                break
            clock.tick(20)
        return True
    finally:
        try:
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                pygame.mixer.quit()
        except Exception:
            pass


def _speak_windows_sapi(text: str, voice_name: Optional[str] = None) -> bool:
    """Deterministic offline Windows SAPI fallback using UTF-16LE -EncodedCommand."""
    if os.name != "nt":
        return False

    select_line = ""
    if voice_name:
        escaped_voice = voice_name.replace("'", "''")
        select_line = f"try {{ $s.SelectVoice('{escaped_voice}') }} catch {{}}\n"

    escaped_text = text.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "$s.Volume = 100\n"
        f"{select_line}"
        f"$s.Speak('{escaped_text}')\n"
    )
    encoded_cmd = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-EncodedCommand", encoded_cmd],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def TTS(
    Text: str,
    func: Optional[Callable[[Optional[bool]], bool]] = None,
    fallback_voice: Optional[str] = None,
) -> bool:
    clean_text = " ".join(str(Text or "").split()).strip()
    if not clean_text:
        return False

    def _keep_playing() -> bool:
        if func is None:
            return True
        try:
            return func(None) is not False
        except TypeError:
            try:
                return func() is not False
            except Exception:
                return True
        except Exception:
            return True

    with _SPEAK_LOCK:
        voice = (
            AssistantVoice
            if isinstance(AssistantVoice, str) and AssistantVoice.strip()
            else "en-CA-LiamNeural"
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix="jarvis_tts_",
            suffix=".mp3",
            dir=str(DATA_DIR if DATA_DIR.exists() else tempfile.gettempdir()),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)

        try:
            asyncio.run(_synthesize_edge_mp3(clean_text, tmp_path, voice))
            if _play_mp3_with_pygame(tmp_path, _keep_playing):
                try:
                    if DEFAULT_AUDIO_PATH.parent.exists():
                        os.replace(tmp_path, DEFAULT_AUDIO_PATH)
                except OSError:
                    pass
                return True
        except Exception as exc:
            print(f"[TTS] edge-tts/pygame path failed, falling back to SAPI: {exc}")
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            if callable(func):
                try:
                    func(False)
                except Exception:
                    pass

        return _speak_windows_sapi(clean_text, voice_name=fallback_voice)


def TextToSpeech(Text: str, func: Optional[Callable[[Optional[bool]], bool]] = None) -> bool:
    clean_text = str(Text or "").strip()
    if not clean_text:
        return False
    return TTS(clean_text, func=func)

    sentences = [s.strip() for s in clean_text.split(".") if s.strip()]
    responses = [
        "The rest of the result has been printed to the chat screen, kindly check it out sir.",
        "The rest of the text is now on the chat screen, sir, please check it.",
        "You can see the rest of the text on the chat screen, sir.",
        "The remaining part of the text is now on the chat screen, sir.",
        "Sir, you'll find more text on the chat screen for you to see.",
        "The rest of the answer is now on the chat screen, sir.",
        "Sir, please look at the chat screen, the rest of the answer is there.",
        "You'll find the complete answer on the chat screen, sir.",
        "The next part of the text is on the chat screen, sir.",
        "Sir, please check the chat screen for more information.",
    ]

    if len(sentences) > 4 and len(clean_text) > 250:
        spoken = ". ".join(sentences[0:2]) + ". " + random.choice(responses)
    else:
        spoken = clean_text

    return TTS(spoken, func=func)


if __name__ == "__main__":
    while True:
        user_in = input("Enter the text (or 'quit'): ").strip()
        if user_in.lower() in ("quit", "exit"):
            break
        TextToSpeech(user_in)