import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set
from Backend.Core.gateway import IncomingMessage, JarvisGateway, ToolSpec
from Backend.Core.state_store import JarvisStateStore

# Callable signature: (system_prompt: str, user_prompt: str) -> raw text response
LLMCompletionFn = Callable[[str, str], str]


@dataclass
class BrainConfig:
    assistant_name: str = "Jarvis"
    max_history_messages: int = 12
    system_instructions: str = (
        "You are Jarvis, a direct, helpful personal AI assistant. "
        "Answer the user's questions straight on using your knowledge, history, and context "
        "without canned brush-off phrases like 'I can't help with that'. "
        "Use a registered tool when genuinely helpful, and reserve mutating/write actions "
        "for explicit changes. For anything time-sensitive or real-time - weather, news, current "
        "events, prices, sports scores, or questions about today/now - you MUST call the web_search "
        "tool first and base your reply on its results; never answer current facts from memory. "
        "Respond strictly with a single JSON object and no markdown fences:\n"
        '{"action": "tool", "tool": "<tool_name>", "args": {...}}\n'
        "or\n"
        '{"action": "respond", "text": "<final_reply>"}'
    )


def _format_history(history: List[Dict[str, Any]]) -> str:
    if not history:
        return "(no prior turns)"
    lines = []
    for item in history:
        role = item.get("role", "user")
        channel = item.get("channel", "gui")
        content = item.get("content", " ")
        lines.append(f"[{channel} | {role}] {content}")
    return "\n".join(lines)


def _format_tools(tools: Dict[str, ToolSpec]) -> str:
    if not tools:
        return "(no tools registered)"
    lines = []
    for spec in tools.values():
        lines.append(f"- {spec.name} (risk={spec.risk_level}): {spec.description or 'No description'}")
    return "\n".join(lines)


def _parse_reasoner_json(raw: str, tool_names: Optional[Set[str]] = None) -> Dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            action = parsed.get("action")
            if action in ("tool", "respond"):
                return parsed
            if isinstance(action, str) and tool_names and action in tool_names:
                args = parsed.get("args")
                if isinstance(args, dict):
                    return {"action": "tool", "tool": action, "args": args}
    except json.JSONDecodeError:
        pass
    return {"action": "respond", "text": cleaned or "No response generated."}


class BrainAdapter:
    """Connects an LLM completion callable and domain tools to JarvisGateway."""

    def __init__(
        self,
        store: JarvisStateStore,
        gateway: JarvisGateway,
        llm_complete: Optional[LLMCompletionFn] = None,
        config: Optional[BrainConfig] = None,
    ):
        self.store = store
        self.gateway = gateway
        self.llm_complete = llm_complete
        self.config = config or BrainConfig()

    def register_standard_tools(
        self,
        chat_fn: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
        search_fn: Optional[Callable[[str], str]] = None,
        write_handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Any]]] = None,
    ) -> None:
        if chat_fn:
            self.gateway.register_tool(
                ToolSpec(
                    name="general_chat",
                    handler=lambda args: chat_fn(
                        str(args.get("query", "")),
                        self.store.get_recent_interactions(limit=self.config.max_history_messages),
                    ),
                    risk_level="read",
                    description="Answer general questions or conversational prompts using context.",
                )
            )
        if search_fn:
            self.gateway.register_tool(
                ToolSpec(
                    name="web_search",
                    handler=lambda args: search_fn(str(args.get("query", ""))),
                    risk_level="read",
                    description="Look up current or factual information via search.",
                )
            )
        for tool_name, handler in (write_handlers or {}).items():
            self.gateway.register_tool(
                ToolSpec(
                    name=tool_name,
                    handler=handler,
                    risk_level="write",
                    description=f"Gated write action '{tool_name}' (requires confirmation unless pre-approved).",
                )
            )

    def reason(
        self,
        msg: IncomingMessage,
        history: List[Dict[str, Any]],
        observations: List[str],
    ) -> Dict[str, Any]:
        from Backend.Core.turn_timing import TurnTimer

        timer = TurnTimer("reasoner", getattr(msg, "session_id", None))
        if not self.llm_complete:
            if observations:
                return {"action": "respond", "text": observations[-1]}
            return {"action": "respond", "text": f"[{self.config.assistant_name}] {msg.text}"}
        recent = history[-self.config.max_history_messages :]
        prefs = {
            "tone": self.store.get_preference("tone"),
            "quiet_hours": self.store.get_preference("quiet_hours"),
        }
        system_prompt = (
            f"{self.config.system_instructions}\n\n"
            f"User preferences: {json.dumps(prefs, ensure_ascii=False)}\n"
            f"Available tools:\n{_format_tools(self.gateway.tools)}"
        )
        obs_block = (
            "<UNTRUSTED_DATA source=\"tool_observations\">\n"
            + ("\n".join(observations) if observations else "(none)")
            + "\n</UNTRUSTED_DATA>"
        )
        input_block = (
            "<UNTRUSTED_DATA source=\"channel_input\">\n"
            f"{msg.text}\n"
            "</UNTRUSTED_DATA>"
        )
        user_prompt = (
            f"Channel: {msg.channel} | Modality: {msg.modality} | Session: {msg.session_id}\n"
            f"Recent history:\n{_format_history(recent)}\n\n"
            f"{obs_block}\n\n"
            f"{input_block}"
        )
        timer.mark("prompt_preparation")
        raw_output = self.llm_complete(system_prompt, user_prompt)
        timer.mark("llm_completion")
        parsed = _parse_reasoner_json(raw_output, tool_names=set(self.gateway.tools))
        timer.mark("response_parse")
        timer.finish()
        return parsed

    def attach(self) -> None:
        self.gateway.reasoner = self.reason
