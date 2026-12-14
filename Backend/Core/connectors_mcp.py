import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class PinnedMcpTool:
    name: str
    schema_hash: str
    handler: Callable[[Dict[str, Any]], Any]
    allowed_scopes: List[str] = field(default_factory=lambda: ["read"])


class McpAndConnectorRegistry:
    """Pins MCP schemas, registers external connectors, loads skills, and defines Scale profile."""

    def __init__(self, skills_dir: Optional[str] = None):
        self.skills_dir = Path(skills_dir or "Skills")
        self._pinned_tools: Dict[str, PinnedMcpTool] = {}
        self._connectors: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def compute_schema_hash(schema: Dict[str, Any]) -> str:
        raw = json.dumps(schema, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def register_pinned_tool(
        self,
        name: str,
        schema: Dict[str, Any],
        handler: Callable[[Dict[str, Any]], Any],
        allowed_scopes: Optional[List[str]] = None,
    ) -> str:
        digest = self.compute_schema_hash(schema)
        self._pinned_tools[name] = PinnedMcpTool(
            name=name,
            schema_hash=digest,
            handler=handler,
            allowed_scopes=list(allowed_scopes or ["read"]),
        )
        return digest

    def invoke_pinned_tool(
        self,
        name: str,
        schema: Dict[str, Any],
        args: Dict[str, Any],
        granted_scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        tool = self._pinned_tools.get(name)
        if not tool:
            return {"ok": False, "error": f"Unregistered MCP tool: {name}"}
        current_hash = self.compute_schema_hash(schema)
        if current_hash != tool.schema_hash:
            return {"ok": False, "quarantined": True, "error": f"Schema drift detected for MCP tool '{name}'"}
        scopes = set(granted_scopes or [])
        if not set(tool.allowed_scopes).issubset(scopes):
            return {"ok": False, "error": f"Missing required scopes {tool.allowed_scopes} for '{name}'"}
        return {"ok": True, "result": tool.handler(args)}

    def register_connector(self, provider: str, scopes: List[str], secret_env_key: str) -> None:
        self._connectors[provider] = {
            "provider": provider,
            "scopes": list(scopes),
            "secret_env_key": secret_env_key,
        }

    def list_connectors(self) -> List[Dict[str, Any]]:
        return list(self._connectors.values())

    def load_skill(self, skill_name: str) -> Optional[str]:
        skill_file = self.skills_dir / skill_name / "SKILL.md"
        if skill_file.exists() and skill_file.is_file():
            return skill_file.read_text(encoding="utf-8")
        return None

    @staticmethod
    def scale_profile_spec() -> Dict[str, Any]:
        return {
            "profile": "scale",
            "stores": ["PostgreSQL+pgvector", "Redis", "Qdrant"],
            "separate_from_lite": True,
        }