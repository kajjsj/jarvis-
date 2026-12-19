import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional
from Backend.Core.state_store import JarvisStateStore

TaskHandler = Callable[[Dict[str, Any], Dict[str, Any], Callable[[Dict[str, Any]], None]], Dict[str, Any]]

class CheckpointTaskRunner:
    """Executes background tasks with persisted checkpoints and crash recovery."""

    def __init__(self, store: JarvisStateStore, poll_interval: float = 0.25):
        self.store = store
        self.poll_interval = poll_interval
        self._handlers: Dict[str, TaskHandler] = {}

    def register_handler(self, task_type: str, handler: TaskHandler) -> None:
        self._handlers[task_type] = handler

    def enqueue(
        self,
        task_type: str,
        payload: Dict[str, Any],
        channel: str = "gui",
        session_id: str = "default",
        task_id: Optional[str] = None,
    ) -> str:
        tid = task_id or str(uuid.uuid4())
        self.store.create_task(
            task_id=tid,
            task_type=task_type,
            channel=channel,
            session_id=session_id,
            payload=payload,
        )
        return tid

    def recover_interrupted_tasks(self, auto_requeue_idempotent: bool = False) -> int:
        """Safely handles tasks left in 'running' state after a crash/restart."""
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self.store._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT task_id, payload_json FROM tasks WHERE status = 'running'").fetchall()
            changed = 0
            for r in rows:
                payload = json.loads(r["payload_json"] or "{}")
                can_retry = bool(auto_requeue_idempotent and isinstance(payload, dict) and payload.get("idempotent_retry") is True)
                next_status = "queued" if can_retry else "interrupted"
                note = None if can_retry else "Interrupted while running; skipped automatic replay to prevent duplicate side effects."
                cur = conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, error_text = COALESCE(?, error_text), updated_at = ?
                    WHERE task_id = ? AND status = 'running'
                    """,
                    (next_status, note, now_iso, r["task_id"]),
                )
                changed += cur.rowcount
            conn.commit()
            return changed
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def run_next_task(self) -> bool:
        """Claims and runs one queued task. Returns True if a task was processed."""
        with self.store._connect() as conn:
            rows = conn.execute(
                """
                SELECT task_id
                FROM tasks
                WHERE status = 'queued'
                ORDER BY created_at ASC
                """
            ).fetchall()
            
        for row in rows:
            task_id = row["task_id"]
            
            # Atomically attempt to claim the task. If another worker claimed it first, 
            # claim_task returns False and we safely continue to the next candidate.
            if not self.store.claim_task(task_id):
                continue
                
            task = self.store.get_task(task_id)
            if not task:
                continue
                
            handler = self._handlers.get(task["task_type"])
            if not handler:
                self.store.update_task_checkpoint(
                    task_id=task_id,
                    checkpoint=task["checkpoint"],
                    status="failed",
                    error_text=f"No handler registered for task_type '{task['task_type']}'",
                )
                return True
                
            def save_checkpoint(step_state: Dict[str, Any]) -> None:
                merged = dict(task["checkpoint"])
                merged.update(step_state)
                task["checkpoint"] = merged
                self.store.update_task_checkpoint(
                    task_id=task_id,
                    checkpoint=merged,
                    status="running",
                )
                
            try:
                final_checkpoint = handler(task["payload"], dict(task["checkpoint"]), save_checkpoint)
                merged_final = dict(task["checkpoint"])
                if isinstance(final_checkpoint, dict):
                    merged_final.update(final_checkpoint)
                self.store.update_task_checkpoint(
                    task_id=task_id,
                    checkpoint=merged_final,
                    status="completed",
                    error_text=None,
                )
            except Exception as exc:
                self.store.update_task_checkpoint(
                    task_id=task_id,
                    checkpoint=task["checkpoint"],
                    status="failed",
                    error_text=str(exc),
                )
            return True
            
        return False

    def run_forever(self, stop_flag: Optional[Callable[[], bool]] = None) -> None:
        self.recover_interrupted_tasks()
        while True:
            if stop_flag and stop_flag():
                break
            worked = self.run_next_task()
            if not worked:
                time.sleep(self.poll_interval)