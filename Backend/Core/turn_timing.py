"""Small console timing helpers for tracing Jarvis turn latency."""

import time
from typing import Optional


class TurnTimer:
    """Measures elapsed time between named stages and emits one-line logs."""

    def __init__(self, scope: str, turn_id: Optional[str] = None) -> None:
        self.scope = scope
        self.turn_id = turn_id
        self.started = time.perf_counter()
        self.last = self.started

    def mark(self, stage: str) -> float:
        now = time.perf_counter()
        elapsed = now - self.last
        self.last = now
        suffix = f" turn={self.turn_id}" if self.turn_id else ""
        print(f"[TIMING] {self.scope}{suffix} {stage}={elapsed:.2f}s", flush=True)
        return elapsed

    def finish(self) -> float:
        elapsed = time.perf_counter() - self.started
        suffix = f" turn={self.turn_id}" if self.turn_id else ""
        print(f"[TIMING] {self.scope}{suffix} total={elapsed:.2f}s", flush=True)
        return elapsed
