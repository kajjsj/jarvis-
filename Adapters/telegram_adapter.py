import json
import os
import threading
import time
import ssl
import uuid
import certifi
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse
from dotenv import load_dotenv
from Backend.Core.bootstrap import create_jarvis_runtime
from Backend.Core.runtime import JarvisRuntime

load_dotenv()

TELEGRAM_MAX_MESSAGE_LEN = 4096

def _build_ssl_context() -> ssl.SSLContext:
    insecure = (os.getenv("TELEGRAM_INSECURE_SSL") or "").strip().lower() in ("1", "true", "yes")
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    ca_bundle = (os.getenv("TELEGRAM_CA_BUNDLE") or os.getenv("SSL_CERT_FILE") or "").strip()
    if ca_bundle:
        return ssl.create_default_context(cafile=ca_bundle)
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()

def _parse_allowed_chat_ids(raw: Optional[str]) -> Set[int]:
    if not raw:
        return set()
    ids: Set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            ids.add(int(item))
        except ValueError:
            continue
    return ids

def _split_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LEN) -> List[str]:
    clean = (text or "").strip()
    if not clean:
        return ["(empty response)"]
    if len(clean) <= limit:
        return [clean]
    chunks: List[str] = []
    remaining = clean
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, limit)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].strip() or remaining[:limit])
        remaining = remaining[split_at:].lstrip()
    return chunks

class TelegramPollingAdapter:
    """Long-polling Telegram Bot adapter feeding JarvisRuntime.submit_input()."""

    def __init__(
        self,
        runtime: JarvisRuntime,
        bot_token: Optional[str] = None,
        allowed_chat_ids: Optional[Set[int]] = None,
        poll_timeout: int = 25,
        retry_delay: float = 3.0,
        sync_gui_files: bool = False,
    ):
        token = (bot_token or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
        if not token:
            raise ValueError("Missing TELEGRAM_BOT_TOKEN environment variable or bot_token argument.")
        self.runtime = runtime
        self.bot_token = token
        self.api_base = f"https://api.telegram.org/bot{self.bot_token}"
        self.allowed_chat_ids = (
            allowed_chat_ids
            if allowed_chat_ids is not None
            else _parse_allowed_chat_ids(os.getenv("TELEGRAM_ALLOWED_CHAT_IDS"))
        )
        self.poll_timeout = poll_timeout
        self.retry_delay = retry_delay
        self.sync_gui_files = sync_gui_files
        self.ssl_context = _build_ssl_context()
        self._offset: Optional[int] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _api_call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: float = 35.0,
        context: Optional[ssl.SSLContext] = None,
    ) -> Dict[str, Any]:
        ctx = context if context is not None else self.ssl_context
        url = f"{self.api_base}/{method}"
        parsed_url = urlparse(url)
        if parsed_url.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme}")
        data: Optional[bytes] = None
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        if params is not None:
            encoded = {
                k: (json.dumps(v) if isinstance(v, (dict, list)) else str(v))
                for k, v in params.items()
                if v is not None
            }
            data = urllib.parse.urlencode(encoded).encode("utf-8")

        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url, data=data, headers=headers, method="POST" if data is not None else "GET"
                )
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:  # nosec B310
                    raw_body = resp.read().decode("utf-8")
                payload = json.loads(raw_body)
                if not isinstance(payload, dict) or not payload.get("ok"):
                    raise RuntimeError(f"Telegram API '{method}' failed: {payload}")
                return payload
            except (urllib.error.URLError, TimeoutError, ssl.SSLError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5)
        raise last_exc  # type: ignore[misc]


    def get_updates(self) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {
            "timeout": self.poll_timeout,
            "allowed_updates": ["message", "callback_query"],
        }
        if self._offset is not None:
            params["offset"] = self._offset
        res = self._api_call("getUpdates", params=params, timeout=self.poll_timeout + 10)
        updates = res.get("result") or []
        for upd in updates:
            upd_id = upd.get("update_id")
            if isinstance(upd_id, int):
                self._offset = upd_id + 1
        return updates

    def send_message(
        self,
        chat_id: int,
        text: str,
        reply_to_message_id: Optional[int] = None,
        reply_markup: Optional[Dict[str, Any]] = None,
    ) -> None:
        chunks = _split_telegram_text(text)
        for idx, chunk in enumerate(chunks):
            params: Dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
            }
            if reply_to_message_id is not None and idx == 0:
                params["reply_to_message_id"] = reply_to_message_id
            if reply_markup is not None and idx == len(chunks) - 1:
                params["reply_markup"] = reply_markup
            self._api_call("sendMessage", params=params, timeout=15.0, context=self.ssl_context)

    def _is_authorized(self, chat_id: int) -> bool:
        if not self.allowed_chat_ids:
            return True
        return chat_id in self.allowed_chat_ids

    def handle_callback_query(self, callback_query: Dict[str, Any]) -> Optional[str]:
        cb_id = callback_query.get("id")
        data = callback_query.get("data") or ""
        msg = callback_query.get("message") or {}
        chat_id = (msg.get("chat") or {}).get("id")
        from_user = callback_query.get("from") or {}
        user_chat_id = chat_id if isinstance(chat_id, int) else from_user.get("id")

        if isinstance(user_chat_id, int) and not self._is_authorized(user_chat_id):
            return None

        if ":" not in data:
            if cb_id:
                self._api_call("answerCallbackQuery", {"callback_query_id": cb_id, "text": "Invalid action."}, timeout=10.0)
            return None

        action, approval_id = data.split(":", 1)
        
        if action == "approve":
            outcome = self.runtime.gateway.approve_pending_action(approval_id)
            if not outcome.get("ok"):
                msg_text = f"Approval failed ({outcome.get('reason', 'invalid')}): {outcome.get('error', '')}"
                if cb_id:
                    self._api_call("answerCallbackQuery", {"callback_query_id": cb_id, "text": outcome.get("reason", "Failed")}, timeout=10.0)
                if isinstance(chat_id, int):
                    self.send_message(chat_id, msg_text)
                return msg_text
            reply = f"Approved & executed: {outcome.get('result', outcome)}"
            if cb_id:
                self._api_call("answerCallbackQuery", {"callback_query_id": cb_id, "text": "Approved"}, timeout=10.0)
            if isinstance(chat_id, int):
                self.send_message(chat_id, reply)
            return reply

        if action == "reject":
            outcome = self.runtime.gateway.reject_pending_action(approval_id)
            reply = (
                f"Rejected '{outcome.get('tool', approval_id)}'."
                if outcome.get("ok")
                else f"Reject failed ({outcome.get('reason', 'invalid')})."
            )
            if cb_id:
                self._api_call("answerCallbackQuery", {"callback_query_id": cb_id, "text": "Rejected"}, timeout=10.0)
            if isinstance(chat_id, int):
                self.send_message(chat_id, reply)
            return reply
            
        return None

    def handle_update(self, update: Dict[str, Any]) -> Optional[str]:
        callback_query = update.get("callback_query")
        if isinstance(callback_query, dict):
            return self.handle_callback_query(callback_query)

        message = update.get("message")
        if not isinstance(message, dict):
            return None

        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            return None

        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        if not isinstance(chat_id, int):
            return None

        if not self._is_authorized(chat_id):
            return None

        from_user = message.get("from") or {}
        sender = (
            from_user.get("username")
            or " ".join(
                part for part in [from_user.get("first_name"), from_user.get("last_name")] if part
            )
            or str(from_user.get("id") or chat_id)
        )

        clean_text = text.strip()
        if clean_text == "/start":
            reply = "Jarvis online on Telegram. Send any message or command to begin."
            self.send_message(chat_id, reply, reply_to_message_id=message.get("message_id"))
            return reply

        reply = self.runtime.submit_input(
            text=clean_text,
            channel="telegram",
            session_id=f"telegram:{chat_id}",
            sender=str(sender),
            modality="text",
            metadata={
                "chat_id": chat_id,
                "message_id": message.get("message_id"),
                "chat_type": chat.get("type"),
            },
            sync_gui_files=self.sync_gui_files,
        )

        gateway = getattr(self.runtime, "gateway", None)
        pop_prompt = getattr(gateway, "pop_pending_approval_prompt", None)
        approval_prompt = pop_prompt() if callable(pop_prompt) else None
        if isinstance(approval_prompt, dict):
            markup = {
                "inline_keyboard": [[
                    {
                        "text": "Approve",
                        "callback_data": approval_prompt["approve_callback"],
                    },
                    {
                        "text": "Reject",
                        "callback_data": approval_prompt["reject_callback"],
                    },
                ]]
            }
            self.send_message(
                chat_id,
                approval_prompt["text"],
                reply_to_message_id=message.get("message_id"),
                reply_markup=markup,
            )
            return reply
        else:
            # Ensure normal replies are actually sent to Telegram
            self.send_message(chat_id, reply, reply_to_message_id=message.get("message_id"))
            
        return reply

    def poll_once(self) -> int:
        updates = self.get_updates()
        for upd in updates:
            try:
                self.handle_update(upd)
            except Exception as exc:
                print(f"[TelegramAdapter] Error handling update {upd.get('update_id')}: {exc}")
        return len(updates)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except urllib.error.URLError as exc:
                if not self._stop_event.is_set():
                    print(f"[TelegramAdapter] Network/polling retry in {self.retry_delay}s: {exc}")
                    self._stop_event.wait(self.retry_delay)
            except Exception as exc:
                if not self._stop_event.is_set():
                    print(f"[TelegramAdapter] Poll error (retry in {self.retry_delay}s): {exc}")
                    self._stop_event.wait(self.retry_delay)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="JarvisTelegramPoller", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

def run_telegram_adapter(
    bot_token: Optional[str] = None,
    allowed_chat_ids: Optional[Set[int]] = None,
    sync_gui_files: bool = False,
) -> None:
    runtime = create_jarvis_runtime(start_services=True)
    adapter = TelegramPollingAdapter(
        runtime=runtime,
        bot_token=bot_token,
        allowed_chat_ids=allowed_chat_ids,
        sync_gui_files=sync_gui_files,
    )
    print("Telegram long-polling adapter running. Press Ctrl+C to stop.")
    adapter.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping Telegram adapter...")
    finally:
        adapter.stop()
        runtime.stop_background_services()

if __name__ == "__main__":
    run_telegram_adapter()