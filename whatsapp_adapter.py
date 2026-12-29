import hashlib
import hmac
import json
import os
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Set
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

from Backend.Core.bootstrap import create_jarvis_runtime
from Backend.Core.runtime import JarvisRuntime

load_dotenv()

WHATSAPP_MAX_MESSAGE_LEN = 4096
MAX_WEBHOOK_BYTES = 1_048_576

def _build_ssl_context() -> ssl.SSLContext:
    insecure = (os.getenv("WHATSAPP_INSECURE_SSL") or "").strip().lower() in ("1", "true", "yes")
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    ca_bundle = (os.getenv("WHATSAPP_CA_BUNDLE") or os.getenv("SSL_CERT_FILE") or "").strip()
    if ca_bundle:
        return ssl.create_default_context(cafile=ca_bundle)

    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()

def _parse_allowed_numbers(raw: Optional[str]) -> Set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}

def _split_whatsapp_text(text: str, limit: int = WHATSAPP_MAX_MESSAGE_LEN) -> List[str]:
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

def _verify_hub_signature(raw_body: bytes, signature_header: Optional[str], app_secret: Optional[str]) -> bool:
    secret = (app_secret or os.getenv("WHATSAPP_APP_SECRET") or "").strip()
    if not secret:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    provided = signature_header.split("=", 1)[1].strip()
    return hmac.compare_digest(expected, provided)

class WhatsAppBridge:
    """Bridges WhatsApp Cloud API messages and HITL approvals into JarvisRuntime."""

    def __init__(
        self,
        runtime: JarvisRuntime,
        access_token: Optional[str] = None,
        phone_number_id: Optional[str] = None,
        api_version: str = "v21.0",
        allowed_numbers: Optional[Set[str]] = None,
        sync_gui_files: bool = False,
    ):
        token = (access_token or os.getenv("WHATSAPP_ACCESS_TOKEN") or "").strip()
        phone_id = (phone_number_id or os.getenv("WHATSAPP_PHONE_NUMBER_ID") or "").strip()

        if not token:
            raise ValueError("Missing WHATSAPP_ACCESS_TOKEN environment variable or access_token argument.")
        if not phone_id:
            raise ValueError("Missing WHATSAPP_PHONE_NUMBER_ID environment variable or phone_number_id argument.")

        self.runtime = runtime
        self.access_token = token
        self.phone_number_id = phone_id
        self.api_version = (api_version or os.getenv("WHATSAPP_API_VERSION") or "v21.0").strip("/")
        self.allowed_numbers = (
            allowed_numbers
            if allowed_numbers is not None
            else _parse_allowed_numbers(os.getenv("WHATSAPP_ALLOWED_NUMBERS"))
        )
        self.sync_gui_files = sync_gui_files
        self.ssl_context = _build_ssl_context()

    def is_authorized(self, wa_id: str) -> bool:
        clean_id = str(wa_id or "").strip()
        if not clean_id:
            return False
        if self.allowed_numbers:
            return clean_id in self.allowed_numbers
        allow_all = (os.getenv("WHATSAPP_ALLOW_ALL_SENDERS") or "").strip().lower() in ("1", "true", "yes")
        return allow_all

    def _post_message(self, payload: Dict[str, Any], timeout: float = 20.0) -> Dict[str, Any]:
        url = f"https://graph.facebook.com/{self.api_version}/{self.phone_number_id}/messages"
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout, context=self.ssl_context) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}

    def send_text(self, to_wa_id: str, text: str) -> None:
        for chunk in _split_whatsapp_text(text):
            self._post_message(
                {
                    "messaging_product": "whatsapp",
                    "recipient_type": "individual",
                    "to": to_wa_id,
                    "type": "text",
                    "text": {"preview_url": False, "body": chunk},
                }
            )

    def send_approval_prompt(
        self,
        to_wa_id: str,
        approval_id: str,
        tool_name: str,
        tool_args: Dict[str, Any],
        expires_at: str,
    ) -> None:
        body_text = (
            f"Confirmation required ({tool_name})\n"
            f"Args: {json.dumps(tool_args, ensure_ascii=False)}\n"
            f"Expires: {expires_at}\n"
            f"Reply: approve {approval_id} or reject {approval_id}"
        )[:1024]

        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_wa_id,
            "type": "interactive",
            "interactive": {
                "type": "button",
                "body": {"text": body_text},
                "action": {
                    "buttons": [
                        {
                            "type": "reply",
                            "reply": {"id": f"approve:{approval_id}", "title": "Approve"},
                        },
                        {
                            "type": "reply",
                            "reply": {"id": f"reject:{approval_id}", "title": "Reject"},
                        },
                    ]
                },
            },
        }
        try:
            self._post_message(payload)
        except Exception:
            self.send_text(to_wa_id, body_text)

    def _resolve_action_command(self, raw_text: str) -> Optional[str]:
        parts = raw_text.strip().split()
        if len(parts) != 2:
            return None

        cmd = parts[0].lower().lstrip("!/")
        approval_id = parts[1].strip()

        if cmd == "approve":
            outcome = self.runtime.gateway.approve_pending_action(approval_id)
            if outcome.get("ok"):
                return f"Approved & executed: {outcome.get('result', outcome)}"
            return f"Approval failed ({outcome.get('reason', 'invalid')}): {outcome.get('error', '')}"

        if cmd == "reject":
            outcome = self.runtime.gateway.reject_pending_action(approval_id)
            return (
                f"Rejected '{outcome.get('tool', approval_id)}'."
                if outcome.get("ok")
                else f"Reject failed ({outcome.get('reason', 'invalid')})."
            )
        return None

    def handle_inbound_message(
        self,
        wa_id: str,
        text: str,
        sender_name: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> Optional[str]:
        clean_wa_id = str(wa_id or "").strip()
        clean_text = (text or "").strip()
        if not clean_wa_id or not clean_text:
            return None
        if not self.is_authorized(clean_wa_id):
            return None

        if ":" in clean_text and clean_text.split(":", 1)[0].lower() in ("approve", "reject"):
            action, approval_id = clean_text.split(":", 1)
            reply = self._resolve_action_command(f"{action.lower()} {approval_id.strip()}")
            if reply:
                self.send_text(clean_wa_id, reply)
                return reply

        cmd_reply = self._resolve_action_command(clean_text)
        if cmd_reply:
            self.send_text(clean_wa_id, cmd_reply)
            return cmd_reply

        sender = (sender_name or "").strip() or clean_wa_id
        reply = self.runtime.submit_input(
            text=clean_text,
            channel="whatsapp",
            session_id=f"whatsapp:{clean_wa_id}",
            sender=sender,
            modality="text",
            metadata={
                "wa_id": clean_wa_id,
                "message_id": message_id,
            },
            sync_gui_files=self.sync_gui_files,
        )

        pending = getattr(self.runtime.gateway, "last_pending_write", None)
        if isinstance(pending, dict) and pending.get("approval_id"):
            self.runtime.gateway.last_pending_write = None
            self.send_approval_prompt(
                to_wa_id=clean_wa_id,
                approval_id=str(pending["approval_id"]),
                tool_name=str(pending.get("tool") or "write_tool"),
                tool_args=pending.get("args") if isinstance(pending.get("args"), dict) else {},
                expires_at=str(pending.get("expires_at") or ""),
            )
        else:
            self.send_text(clean_wa_id, reply)
        return reply

    def handle_webhook_payload(self, payload: Dict[str, Any]) -> int:
        processed = 0
        for entry in payload.get("entry") or []:
            for change in entry.get("changes") or []:
                value = change.get("value") or {}
                contacts_by_wa: Dict[str, str] = {}
                for c in value.get("contacts") or []:
                    wa_id = str(c.get("wa_id") or "").strip()
                    profile_name = str(((c.get("profile") or {}).get("name")) or "").strip()
                    if wa_id and profile_name:
                        contacts_by_wa[wa_id] = profile_name

                for msg in value.get("messages") or []:
                    wa_id = str(msg.get("from") or "").strip()
                    msg_id = str(msg.get("id") or "").strip() or None
                    msg_type = msg.get("type")
                    text_body = ""

                    if msg_type == "text":
                        text_body = str(((msg.get("text") or {}).get("body")) or "").strip()
                    elif msg_type == "interactive":
                        inter = msg.get("interactive") or {}
                        btn_reply = inter.get("button_reply") or {}
                        list_reply = inter.get("list_reply") or {}
                        text_body = str(btn_reply.get("id") or list_reply.get("id") or "").strip()

                    if wa_id and text_body:
                        self.handle_inbound_message(
                            wa_id=wa_id,
                            text=text_body,
                            sender_name=contacts_by_wa.get(wa_id),
                            message_id=msg_id,
                        )
                        processed += 1
        return processed

class WhatsAppWebhookServer:
    """Runs a lightweight HTTP webhook receiver for WhatsApp Cloud API."""

    def __init__(
        self,
        bridge: WhatsAppBridge,
        host: str = "127.0.0.1",
        port: int = 8085,
        verify_token: Optional[str] = None,
        app_secret: Optional[str] = None,
    ):
        self.bridge = bridge
        self.host = host
        self.port = int(port)
        self.verify_token = (verify_token or os.getenv("WHATSAPP_VERIFY_TOKEN") or "").strip()
        self.app_secret = app_secret
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _build_handler(self):
        bridge = self.bridge
        verify_token = self.verify_token
        app_secret = self.app_secret

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                mode = (qs.get("hub.mode") or [""])[0]
                token = (qs.get("hub.verify_token") or [""])[0]
                challenge = (qs.get("hub.challenge") or [""])[0]

                if mode == "subscribe" and verify_token and token == verify_token:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(challenge.encode("utf-8"))
                else:
                    self.send_response(403)
                    self.end_headers()

            def do_POST(self):
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    self.send_response(400)
                    self.end_headers()
                    return

                if length < 0 or length > MAX_WEBHOOK_BYTES:
                    self.send_response(413)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Payload too large"}')
                    return

                raw = self.rfile.read(length) if length > 0 else b"{}"

                if not _verify_hub_signature(raw, self.headers.get("X-Hub-Signature-256"), app_secret):
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Invalid webhook signature"}')
                    return

                try:
                    data = json.loads(raw.decode("utf-8"))
                    if isinstance(data, dict):
                        bridge.handle_webhook_payload(data)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":true}')
                except Exception:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Invalid webhook payload"}')

            def log_message(self, _format: str, *_args: Any) -> None:
                return

        return _Handler

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._server = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="JarvisWhatsAppWebhook",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

def run_whatsapp_adapter(
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    access_token: Optional[str] = None,
    phone_number_id: Optional[str] = None,
    verify_token: Optional[str] = None,
    allowed_numbers: Optional[Set[str]] = None,
    sync_gui_files: bool = False,
    app_secret: Optional[str] = None,
) -> None:
    listen_port = int(port if port is not None else (os.getenv("WHATSAPP_WEBHOOK_PORT") or "8085"))
    runtime = create_jarvis_runtime(start_services=True)
    bridge = WhatsAppBridge(
        runtime=runtime,
        access_token=access_token,
        phone_number_id=phone_number_id,
        allowed_numbers=allowed_numbers,
        sync_gui_files=sync_gui_files,
    )
    server = WhatsAppWebhookServer(
        bridge=bridge,
        host=host,
        port=listen_port,
        verify_token=verify_token,
        app_secret=app_secret,
    )

    print(f"WhatsApp webhook adapter listening on http://{host}:{listen_port}. Press Ctrl+C to stop.")
    server.start()

    try:
        while True:
            threading.Event().wait(1.0)
    except KeyboardInterrupt:
        print("\nStopping WhatsApp adapter...")
    finally:
        server.stop()
        runtime.stop_background_services()

if __name__ == "__main__":
    run_whatsapp_adapter()