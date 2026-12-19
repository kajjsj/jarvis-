import asyncio
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from Backend.Core.layer4_execution import ConnectorActionSpec, Layer4ExecutionGuard


@dataclass
class OAuthConnectorConfig:
    provider: str
    token_url: str
    client_id: str
    client_secret: str
    refresh_token: Optional[str] = None
    scopes: List[str] = None


class LiveConnectorHub:
    """Executes live OAuth token refresh and Gmail/Calendar/Slack API calls through Layer 4."""

    def __init__(self, guard: Layer4ExecutionGuard):
        self.guard = guard
        self._oauth_configs: Dict[str, OAuthConnectorConfig] = {}
        self._register_default_actions()

    def configure_oauth(self, cfg: OAuthConnectorConfig, initial_access_token: Optional[str] = None) -> None:
        key = cfg.provider.strip().lower()
        self._oauth_configs[key] = cfg
        self.guard.register_oauth_connector(
            provider=key,
            scopes=list(cfg.scopes or []),
            secret_env_key=f"{key.upper()}_ACCESS_TOKEN",
            token_value=initial_access_token,
        )

    def refresh_access_token(self, provider: str) -> Optional[str]:
        key = provider.strip().lower()
        cfg = self._oauth_configs.get(key)
        if not cfg or not cfg.refresh_token:
            return self.guard.vault.get_token(key)

        form = urllib.parse.urlencode(
            {
                "grant_type": "refresh_token",
                "refresh_token": cfg.refresh_token,
                "client_id": cfg.client_id,
                "client_secret": cfg.client_secret,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            cfg.token_url,
            data=form,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        new_token = payload.get("access_token")
        if new_token:
            self.guard.vault.set_token(key, str(new_token))
            return str(new_token)
        return None

    @staticmethod
    def _api_json(url: str, token: str, method: str = "GET", body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}

    def _register_default_actions(self) -> None:
        self.guard.register_connector_action(
            ConnectorActionSpec(
                provider="gmail",
                action="list_messages",
                required_scopes=["https://www.googleapis.com/auth/gmail.readonly"],
                mutating=False,
                handler=lambda args, tok: self._api_json(
                    f"https://gmail.googleapis.com/gmail/v1/users/me/messages?maxResults={int(args.get('max_results', 10))}",
                    tok or "",
                ),
            )
        )
        self.guard.register_connector_action(
            ConnectorActionSpec(
                provider="gmail",
                action="send_email",
                required_scopes=["https://www.googleapis.com/auth/gmail.send"],
                mutating=True,
                external_side_effect=True,
                handler=lambda args, tok: self._api_json(
                    "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
                    tok or "",
                    method="POST",
                    body={"raw": args.get("raw", "")},
                ),
            )
        )
        self.guard.register_connector_action(
            ConnectorActionSpec(
                provider="calendar",
                action="list_events",
                required_scopes=["https://www.googleapis.com/auth/calendar.readonly"],
                mutating=False,
                handler=lambda args, tok: self._api_json(
                    f"https://www.googleapis.com/calendar/v1/calendars/{urllib.parse.quote(str(args.get('calendar_id', 'primary')))}/events?maxResults={int(args.get('max_results', 10))}",
                    tok or "",
                ),
            )
        )
        self.guard.register_connector_action(
            ConnectorActionSpec(
                provider="slack",
                action="post_message",
                required_scopes=["chat:write"],
                mutating=True,
                external_side_effect=True,
                handler=lambda args, tok: self._api_json(
                    "https://slack.com/api/chat.postMessage",
                    tok or "",
                    method="POST",
                    body={"channel": args.get("channel"), "text": args.get("text", "")},
                ),
            )
        )

    def call_action(
        self,
        provider: str,
        action: str,
        args: Dict[str, Any],
        origin_layer: int = 2,
        granted_scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return self.guard.execute_connector_action(
            provider=provider,
            action=action,
            args=args,
            origin_layer=origin_layer,
            granted_scopes=granted_scopes,
        )

    def call_mcp_sync(
        self,
        server_target: Any,
        tool_name: str,
        expected_schema: Dict[str, Any],
        args: Dict[str, Any],
        granted_scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return asyncio.run(
            self.guard.call_external_mcp_tool(
                server_target=server_target,
                tool_name=tool_name,
                expected_schema=expected_schema,
                args=args,
                granted_scopes=granted_scopes,
            )
        )