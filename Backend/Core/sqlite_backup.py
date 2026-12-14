import os
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_sqlite_backup(
    source_db_path: str,
    backup_dir: Optional[str] = None,
    keep_last: int = 10,
    checkpoint_wal: bool = True,
) -> Dict[str, Any]:
    """Creates a consistent snapshot of a SQLite database via sqlite3 backup()."""
    src_path = Path(source_db_path).resolve()
    if not src_path.exists():
        return {"ok": False, "error": f"Source database not found: {src_path}"}

    dest_root = Path(backup_dir or os.path.join(os.getcwd(), "Data", "backups")).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    snapshot_name = f"{src_path.stem}_{_utc_stamp()}.sqlite3"
    snapshot_path = (dest_root / snapshot_name).resolve()

    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    dst_conn = sqlite3.connect(str(snapshot_path), timeout=30.0)
    try:
        if checkpoint_wal:
            try:
                src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.OperationalError:
                pass
        src_conn.backup(dst_conn, pages=100)
    finally:
        dst_conn.close()
        src_conn.close()

    pruned: List[str] = []
    if keep_last >= 0:
        snapshots = sorted(
            dest_root.glob(f"{src_path.stem}_*.sqlite3"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_file in snapshots[keep_last:]:
            try:
                old_file.unlink()
                pruned.append(str(old_file))
            except OSError:
                pass

    return {
        "ok": True,
        "source_db": str(src_path),
        "snapshot_path": str(snapshot_path),
        "size_bytes": snapshot_path.stat().st_size if snapshot_path.exists() else 0,
        "pruned_count": len(pruned),
        "pruned_files": pruned,
    }


def list_sqlite_backups(
    db_path: str,
    backup_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists existing SQLite backup snapshots for a given database stem."""
    src_stem = Path(db_path).stem
    dest_root = Path(backup_dir or os.path.join(os.getcwd(), "Data", "backups")).resolve()
    if not dest_root.exists():
        return []
    files = sorted(
        dest_root.glob(f"{src_stem}_*.sqlite3"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [
        {
            "path": str(f),
            "filename": f.name,
            "size_bytes": f.stat().st_size,
            "modified_at": datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat(),
        }
        for f in files
    ]


def restore_sqlite_backup(
    snapshot_path: str,
    target_db_path: str,
    create_safety_copy: bool = True,
) -> Dict[str, Any]:
    """Restores a SQLite backup snapshot into target_db_path."""
    snap = Path(snapshot_path).resolve()
    if not snap.exists() or not snap.is_file():
        return {"ok": False, "error": f"Backup snapshot not found: {snap}"}

    target = Path(target_db_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    safety_path: Optional[str] = None
    if create_safety_copy and target.exists():
        safety_file = target.parent / f"{target.stem}_pre_restore_{_utc_stamp()}.sqlite3"
        shutil.copy2(target, safety_file)
        safety_path = str(safety_file)

    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{target}{suffix}")
        if sidecar.exists():
            try:
                sidecar.unlink()
            except OSError:
                pass

    src_conn = sqlite3.connect(str(snap), timeout=30.0)
    dst_conn = sqlite3.connect(str(target), timeout=30.0)
    try:
        src_conn.backup(dst_conn, pages=100)
    finally:
        dst_conn.close()
        src_conn.close()

    return {
        "ok": True,
        "restored_from": str(snap),
        "target_db": str(target),
        "safety_copy": safety_path,
    }


class PeriodicSqliteBackupRunner:
    """Background timer that snapshots a SQLite database at a fixed interval."""

    def __init__(
        self,
        db_path: str,
        backup_dir: Optional[str] = None,
        interval_seconds: float = 900.0,
        keep_last: int = 10,
    ):
        self.db_path = db_path
        self.backup_dir = backup_dir
        self.interval_seconds = max(5.0, float(interval_seconds))
        self.keep_last = keep_last
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_result: Optional[Dict[str, Any]] = None

    def backup_now(self) -> Dict[str, Any]:
        res = run_sqlite_backup(
            source_db_path=self.db_path,
            backup_dir=self.backup_dir,
            keep_last=self.keep_last,
        )
        self.last_result = res
        return res

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            try:
                self.backup_now()
            except Exception as exc:
                self.last_result = {"ok": False, "error": str(exc)}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="JarvisSqliteBackupLoop",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)