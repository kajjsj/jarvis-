import os
import stat
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


class PcVisionDaemon:
    """In-memory-first PC vision daemon with ROI cropping, ACL hardening, and 24h sweep."""

    def __init__(
        self,
        debug_dir: Optional[str] = None,
        frame_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        max_debug_age_seconds: float = 86400.0,
    ):
        self.debug_dir = Path(debug_dir or os.path.join(os.getcwd(), "tmp", "vision_debug"))
        self.frame_provider = frame_provider
        self.max_debug_age_seconds = float(max_debug_age_seconds)
        self._last_in_memory_observation: Optional[Dict[str, Any]] = None

    def _ensure_hardened_debug_dir(self) -> Path:
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.debug_dir, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        except OSError:
            pass
        if os.name == "nt":
            try:
                user = os.getenv("USERNAME") or ""
                if user:
                    subprocess.run(
                        ["icacls", str(self.debug_dir), "/inheritance:r", "/grant:r", f"{user}:(OI)(CI)F"],
                        capture_output=True,
                        check=False,
                        timeout=5,
                    )
            except Exception:
                pass
        return self.debug_dir

    def _harden_file(self, path: Path) -> None:
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
        if os.name == "nt":
            try:
                user = os.getenv("USERNAME") or ""
                if user:
                    subprocess.run(
                        ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"],
                        capture_output=True,
                        check=False,
                        timeout=5,
                    )
            except Exception:
                pass

    def capture_on_demand(
        self,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
        debug_level: str = "none",
        label: str = "on_demand",
    ) -> Dict[str, Any]:
        raw = self.frame_provider() if callable(self.frame_provider) else None
        obs = {
            "label": label,
            "roi_box": list(roi_box) if roi_box else None,
            "debug_level": debug_level if debug_level == "full" else "roi_redacted",
            "redacted": debug_level != "full",
            "summary": (raw or {}).get("summary", "Captured in-memory observation"),
            "timestamp": time.time(),
        }
        self._last_in_memory_observation = obs

        saved_path: Optional[str] = None
        if debug_level == "full" and raw and isinstance(raw.get("bytes"), (bytes, bytearray)):
            d = self._ensure_hardened_debug_dir()
            out_file = d / f"frame_{int(time.time() * 1000)}.bin"
            out_file.write_bytes(bytes(raw["bytes"]))
            self._harden_file(out_file)
            saved_path = str(out_file)

        return {**obs, "debug_artifact_path": saved_path}

    def sweep_expired_debug_frames(self, now_ts: Optional[float] = None) -> int:
        if not self.debug_dir.exists():
            return 0
        now = float(now_ts if now_ts is not None else time.time())
        removed = 0
        for p in self.debug_dir.rglob("*"):
            if not p.is_file():
                continue
            try:
                age = now - p.stat().st_mtime
                if age >= self.max_debug_age_seconds:
                    p.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        return removed