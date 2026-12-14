import asyncio
import json
import os
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
from vosk import KaldiRecognizer, Model, SetLogLevel

SetLogLevel(-1)

_VOSK_MODEL_LOCK = threading.Lock()
_CACHED_VOSK_MODEL: Optional[Model] = None
_CACHED_VOSK_KEY: Optional[tuple[str, str]] = None


def _get_vosk_model(
    model_path: Optional[str] = None,
    lang: str = "en-us",
) -> Model:
    """Loads and caches a Vosk Model once in a thread-safe manner."""
    global _CACHED_VOSK_MODEL, _CACHED_VOSK_KEY
    resolved_path = (
        model_path
        or os.environ.get("VOSK_MODEL_PATH")
        or os.path.join("models", "vosk-model-small-en-us-0.15")
    )
    cache_key = (resolved_path, lang)

    with _VOSK_MODEL_LOCK:
        if _CACHED_VOSK_MODEL is not None and _CACHED_VOSK_KEY == cache_key:
            return _CACHED_VOSK_MODEL

        if os.path.isdir(resolved_path):
            model = Model(model_path=resolved_path)
        else:
            model = Model(lang=lang)

        _CACHED_VOSK_MODEL = model
        _CACHED_VOSK_KEY = cache_key
        return model


def _extract_text(raw_json: str) -> str:
    if not raw_json:
        return ""
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return ""
    text = payload.get("text", "")
    return text.strip() if isinstance(text, str) else ""


def _extract_partial_text(raw_json: str) -> str:
    if not raw_json:
        return ""
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return ""
    partial = payload.get("partial", "")
    return partial.strip() if isinstance(partial, str) else ""


def resample_to_16k(pcm: np.ndarray, source_rate: int) -> np.ndarray:
    """Fast mono int16 PCM resampler to 16 kHz."""
    pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
    if pcm.size == 0 or source_rate == 16000:
        return pcm
    if source_rate <= 0:
        raise ValueError("source_rate must be positive")
    
    output_size = max(1, int(round(pcm.size * 16000 / source_rate)))
    xp = np.arange(pcm.size, dtype=np.float32)
    x = np.linspace(0.0, float(pcm.size - 1), num=output_size, dtype=np.float32)
    resampled = np.interp(x, xp, pcm.astype(np.float32))
    return np.clip(resampled, -32768.0, 32767.0).astype(np.int16)


def _apply_gain_int16(arr: np.ndarray, gain: float) -> np.ndarray:
    if gain == 1.0:
        return arr
    scaled = arr.astype(np.float32) * np.float32(gain)
    return np.clip(scaled, -32768.0, 32767.0).astype(np.int16)


def transcribe_pcm_16k_vosk(
    pcm_16k: np.ndarray,
    model_path: Optional[str] = None,
    lang: str = "en-us",
) -> str:
    """Transcribes 16 kHz mono int16 PCM samples using Vosk (Batch mode)."""
    pcm_int16 = np.asarray(pcm_16k, dtype=np.int16).reshape(-1)
    if pcm_int16.size == 0:
        return ""
    
    model = _get_vosk_model(model_path=model_path, lang=lang)
    rec = KaldiRecognizer(model, 16000)
    segments: list[str] = []
    
    step_bytes = 8000  # 4000 samples (0.25s @ 16kHz) * 2 bytes/sample
    raw_bytes = pcm_int16.tobytes()
    
    for offset in range(0, len(raw_bytes), step_bytes):
        chunk = raw_bytes[offset : offset + step_bytes]
        if rec.AcceptWaveform(chunk):
            part = _extract_text(rec.Result())
            if part:
                segments.append(part)
                
    tail = _extract_text(rec.FinalResult())
    if tail:
        segments.append(tail)
        
    return " ".join(segments).strip()


def _feed_recognizer(
    rec: KaldiRecognizer,
    audio_q: "queue.Queue[bytes]",
    segments: list[str],
    max_items: int = 32,
) -> bool:
    """Consumes queued 16 kHz mono int16 PCM byte chunks outside the audio callback."""
    processed = 0
    endpoint_detected = False
    while processed < max_items:
        try:
            pcm_bytes = audio_q.get_nowait()
        except queue.Empty:
            break
        processed += 1
        if pcm_bytes and rec.AcceptWaveform(pcm_bytes):
            endpoint_detected = True
            part = _extract_text(rec.Result())
            if part:
                segments.append(part)
    return endpoint_detected


def listen_for_bridge(
    is_active_fn: Optional[Callable[[], bool]] = None,
    input_device: int | None = 1,
    max_seconds: float = 8.0,
    gain: float = 1.5,
    model_size: str = "base.en",
    device: str = "cpu",
    compute_type: str = "int8",
    vosk_model_path: Optional[str] = None,
    vosk_lang: str = "en-us",
    max_queue_chunks: int = 200,
    no_speech_timeout: float = 3.5,
    end_silence_timeout: float = 1.3,
) -> str:
    """Streams mic audio into a queue and decodes via Vosk outside the sounddevice callback."""
    _ = (model_size, device, compute_type)

    dev_info = (
        sd.query_devices(input_device, kind="input")
        if input_device is not None
        else sd.query_devices(kind="input")
    )
    src_sr = int(dev_info["default_samplerate"])

    model = _get_vosk_model(model_path=vosk_model_path, lang=vosk_lang)
    rec = KaldiRecognizer(model, 16000)

    audio_q: queue.Queue[bytes] = queue.Queue(maxsize=max(1, max_queue_chunks))
    dropped_chunks = 0
    has_audio = False
    segments: list[str] = []

    def callback(indata, frames, time_info, status):
        nonlocal dropped_chunks, has_audio
        _ = (frames, time_info, status)
        arr = np.frombuffer(bytes(indata), dtype=np.int16)
        if not arr.size:
            return
        
        has_audio = True
        boosted = _apply_gain_int16(arr, gain)
        pcm_16k = resample_to_16k(boosted, src_sr)
        raw_bytes = pcm_16k.tobytes()
        
        try:
            audio_q.put_nowait(raw_bytes)
        except queue.Full:
            # Drop oldest buffered chunk so live audio never blocks the PortAudio callback
            try:
                audio_q.get_nowait()
            except queue.Empty:
                pass
            dropped_chunks += 1
            try:
                audio_q.put_nowait(raw_bytes)
            except queue.Full:
                dropped_chunks += 1

    blocksize = max(1, int(src_sr * 0.1))  # ~100ms chunks for responsive stop & decoding
    start_ts = time.monotonic()
    last_activity_ts = start_ts
    last_partial = ""
    speech_detected = False

    with sd.RawInputStream(
        samplerate=src_sr,
        blocksize=blocksize,
        dtype="int16",
        channels=1,
        device=input_device,
        callback=callback,
    ):
        while (time.monotonic() - start_ts) < max_seconds:
            if is_active_fn is not None and not is_active_fn():
                break
            previous_segment_count = len(segments)
            endpoint_detected = _feed_recognizer(rec, audio_q, segments, max_items=16)
            now = time.monotonic()
            if len(segments) > previous_segment_count:
                speech_detected = True
                last_activity_ts = now
            partial = _extract_partial_text(rec.PartialResult())
            if partial and partial != last_partial:
                speech_detected = True
                last_partial = partial
                last_activity_ts = now
            # Vosk's AcceptWaveform endpoint indicates speech followed by its
            # configured trailing-silence interval; stop instead of waiting out
            # the full maximum capture window.
            if endpoint_detected and segments:
                break
            inactivity = now - last_activity_ts
            if not speech_detected and inactivity >= no_speech_timeout:
                break
            if speech_detected and inactivity >= end_silence_timeout:
                break
            time.sleep(0.02)

    # Flush remaining audio queued before stream closed
    _feed_recognizer(rec, audio_q, segments, max_items=max_queue_chunks + 16)

    if not has_audio:
        return ""

    tail = _extract_text(rec.FinalResult())
    if tail:
        segments.append(tail)

    return " ".join(segments).strip()


async def listen_for_bridge_async(
    is_active_fn: Optional[Callable[[], bool]] = None,
    input_device: int | None = 1,
    max_seconds: float = 8.0,
    gain: float = 1.5,
    model_size: str = "base.en",
    device: str = "cpu",
    compute_type: str = "int8",
    vosk_model_path: Optional[str] = None,
    vosk_lang: str = "en-us",
    max_queue_chunks: int = 200,
    no_speech_timeout: float = 3.5,
    end_silence_timeout: float = 1.3,
) -> str:
    """Runs listen_for_bridge in a worker thread for asyncio callers."""
    return await asyncio.to_thread(
        listen_for_bridge,
        is_active_fn=is_active_fn,
        input_device=input_device,
        max_seconds=max_seconds,
        gain=gain,
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        vosk_model_path=vosk_model_path,
        vosk_lang=vosk_lang,
        max_queue_chunks=max_queue_chunks,
        no_speech_timeout=no_speech_timeout,
        end_silence_timeout=end_silence_timeout,
    )
