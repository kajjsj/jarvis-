import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from cryptography.fernet import Fernet, InvalidToken

from Backend.Core.connectors_mcp import McpAndConnectorRegistry
from Backend.Core.gateway import JarvisGateway, ToolSpec


class EncryptedTokenVault:
    """Encrypts and decrypts connector OAuth/API tokens using Fernet."""

    def __init__(self, key: Optional[bytes] = None, key_env_var: str = "JARVIS_TOKEN_KEY"):
        raw_key = key
        if raw_key is None and key_env_var:
            env_val = (os.getenv(key_env_var) or "").strip()
            if env_val:
                raw_key = env_val.encode("utf-8")
        if raw_key is None:
            # Generate a fresh key for this process only; it is intentionally
            # not deterministic or persisted when no explicit key is supplied.
            raw_key = Fernet.generate_key()
        self._fernet = Fernet(raw_key)
        self._tokens: Dict[str, str] = {}

    def set_token(self, provider: str, token: str) -> None:
        encrypted = self._fernet.encrypt(token.encode("utf-8")).decode("utf-8")
        self._tokens[provider.strip().lower()] = encrypted

    def get_token(self, provider: str) -> Optional[str]:
        enc = self._tokens.get(provider.strip().lower())
        if not enc:
            return None
        try:
            return self._fernet.decrypt(enc.encode("utf-8")).decode("utf-8")
        except InvalidToken:
            return None


@dataclass
class ConnectorActionSpec:
    provider: str               # "gmail", "calendar", "slack"
    action: str                 # e.g. "list_messages", "send_email", "list_events", "post_message"
    required_scopes: List[str]
    mutating: bool = False
    external_side_effect: bool = False
    handler: Optional[Callable[[Dict[str, Any], Optional[str]], Any]] = None


class Layer4ExecutionGuard:
    """Enforces scopes, Layer 3 mutation blocks, skill sandboxing, and HITL routing."""

    def __init__(
        self,
        registry: McpAndConnectorRegistry,
        vault: Optional[EncryptedTokenVault] = None,
        skills_dir: Optional[str] = None,
    ):
        self.registry = registry
        self.vault = vault or EncryptedTokenVault()
        self.skills_dir = Path(skills_dir or registry.skills_dir or "Skills").resolve()
        self._connectors: Dict[str, Dict[str, Any]] = {}
        self._actions: Dict[str, ConnectorActionSpec] = {}

    def register_oauth_connector(
        self,
        provider: str,
        scopes: List[str],
        secret_env_key: str,
        token_value: Optional[str] = None,
    ) -> None:
        key = provider.strip().lower()
        self.registry.register_connector(key, scopes, secret_env_key)
        self._connectors[key] = {
            "provider": key,
            "scopes": set(scopes),
            "secret_env_key": secret_env_key,
        }
        token = token_value or (os.getenv(secret_env_key) or "").strip()
        if token:
            self.vault.set_token(key, token)

    def register_connector_action(self, spec: ConnectorActionSpec) -> str:
        full_name = f"{spec.provider.strip().lower()}.{spec.action.strip().lower()}"
        self._actions[full_name] = spec
        return full_name

    def check_permission(
        self,
        provider: str,
        action: str,
        origin_layer: int = 2,
        granted_scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        full_name = f"{provider.strip().lower()}.{action.strip().lower()}"
        spec = self._actions.get(full_name)
        if not spec:
            return {"allowed": False, "reason": f"Unknown connector action: {full_name}"}

        # Layer 3 hard-block on mutating or external side-effect actions
        if origin_layer == 3 and (spec.mutating or spec.external_side_effect):
            return {
                "allowed": False,
                "blocked_layer3_write": True,
                "reason": f"Layer 3 cannot execute mutating/external action '{full_name}' directly.",
            }

        conn_info = self._connectors.get(spec.provider.strip().lower(), {})
        effective_scopes: Set[str] = set(granted_scopes or []) | set(conn_info.get("scopes") or set())
        missing = [s for s in spec.required_scopes if s not in effective_scopes]
        if missing:
            return {
                "allowed": False,
                "reason": f"Missing required scopes {missing} for '{full_name}'.",
            }

        return {"allowed": True, "mutating": spec.mutating, "spec": spec}

    def execute_connector_action(
        self,
        provider: str,
        action: str,
        args: Dict[str, Any],
        origin_layer: int = 2,
        granted_scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        perm = self.check_permission(provider, action, origin_layer=origin_layer, granted_scopes=granted_scopes)
        if not perm.get("allowed"):
            return {"ok": False, **{k: v for k, v in perm.items() if k != "allowed"}}

        spec: ConnectorActionSpec = perm["spec"]
        token = self.vault.get_token(spec.provider)
        if not spec.handler:
            return {
                "ok": True,
                "dry_run": True,
                "provider": spec.provider,
                "action": spec.action,
                "has_token": bool(token),
                "args": args,
            }
        return {"ok": True, "result": spec.handler(args, token)}

    def run_skill_script(
        self,
        skill_name: str,
        script_rel_path: str,
        args: Optional[List[str]] = None,
        timeout_seconds: int = 15,
    ) -> Dict[str, Any]:
        skill_root = (self.skills_dir / skill_name).resolve()
        if not skill_root.exists() or not skill_root.is_dir():
            return {"ok": False, "error": f"Skill '{skill_name}' not found."}

        script_path = (skill_root / script_rel_path).resolve()
        if skill_root not in script_path.parents:
            return {"ok": False, "error": "Blocked path traversal outside skill directory."}
        if not script_path.exists() or script_path.suffix.lower() != ".py":
            return {"ok": False, "error": "Skill script must be an existing .py file inside the skill folder."}

        # Minimal environment without leaking unrelated secrets
        safe_env = {
            "PATH": os.getenv("PATH", ""),
            "PYTHONPATH": str(Path.cwd()),
            "PYTHONIOENCODING": "utf-8",
        }
        proc = subprocess.run(
            [sys.executable, str(script_path), *(args or [])],
            cwd=str(skill_root),
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }

    async def call_external_mcp_tool(
        self,
        server_target: Any,
        tool_name: str,
        expected_schema: Dict[str, Any],
        args: Dict[str, Any],
        granted_scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Connects via official MCP SDK Client when available, enforcing schema hash & scopes."""
        try:
            from mcp import Client  # type: ignore
        except ImportError:
            return self.registry.invoke_pinned_tool(
                name=tool_name,
                schema=expected_schema,
                args=args,
                granted_scopes=granted_scopes,
            )

        pinned = self.registry._pinned_tools.get(tool_name)
        if pinned and self.registry.compute_schema_hash(expected_schema) != pinned.schema_hash:
            return {"ok": False, "quarantined": True, "error": f"Schema drift detected for '{tool_name}'."}

        async with Client(server_target) as client:
            tools_res = await client.list_tools()
            remote_tool = next((t for t in getattr(tools_res, "tools", []) if t.name == tool_name), None)
            if remote_tool is not None:
                remote_schema = getattr(remote_tool, "inputSchema", None) or getattr(remote_tool, "input_schema", {})
                if pinned and remote_schema and self.registry.compute_schema_hash(remote_schema) != pinned.schema_hash:
                    return {"ok": False, "quarantined": True, "error": f"Remote MCP schema drift for '{tool_name}'."}
            call_res = await client.call_tool(tool_name, args)
            return {
                "ok": not bool(getattr(call_res, "isError", False) or getattr(call_res, "is_error", False)),
                "structured_content": getattr(call_res, "structuredContent", None) or getattr(call_res, "structured_content", None),
                "content": [getattr(c, "text", str(c)) for c in (getattr(call_res, "content", None) or [])],
            }


def register_layer4_gateway_tools(gateway: JarvisGateway, layer4: Layer4ExecutionGuard) -> None:
    """Exposes Layer 4 connector and skill execution through JarvisGateway's HITL/risk guard."""
    gateway.register_tool(
        ToolSpec(
            name="connector_execute",
            handler=lambda args: layer4.execute_connector_action(
                provider=str(args["provider"]),
                action=str(args["action"]),
                args=dict(args.get("args") or {}),
                origin_layer=2,
            ),
            risk_level="write",
            description="Execute a registered connector action (Gmail, Calendar, Slack) with scope and token checks.",
            allowed_keys=["provider", "action", "args"],
            required_keys=["provider", "action"],
        )
    )
    gateway.register_tool(
        ToolSpec(
            name="skill_run_script",
            handler=lambda args: layer4.run_skill_script(
                skill_name=str(args["skill_name"]),
                script_rel_path=str(args["script_rel_path"]),
                args=[str(x) for x in (args.get("args") or [])],
            ),
            risk_level="write",
            description="Run a sandboxed Python helper script inside a registered skill directory.",
            allowed_keys=["skill_name", "script_rel_path", "args"],
            required_keys=["skill_name", "script_rel_path"],
        )
    )
