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
        "NORMAL CHAT: For greetings, questions, explanations, and general conversation, answer "
        "directly in text and NEVER call build_3d_scene. "
        "3D/CAD REQUESTS: Call build_3d_scene ONLY when the user explicitly asks to create, "
        "build, edit, rebuild, inspect, or render a 3D model or scene. Call it at most once "
        "for each user request; after a successful build, answer from that result and do not "
        "build another version in the same turn. For a new/fresh model, ALWAYS pass 'fresh': true, "
        "'parent_id': null, and a complete card so no earlier model parts are reused. Never omit "
        "'fresh' or 'parent_id' on a new model and never rely on the server to detect it: if the "
        "user says 'do not reuse or merge prior parts' or asks for a fresh build, that means "
        "'fresh': true with 'parent_id': null. For edits "
        "or variations, pass the existing 'parent_id'. Pass 'prompt' and a full "
        "'card' object containing 'params', 'parts', 'palette', 'camera', and 'env' (use 'preset' "
        "only when matching an existing module, or omit / use 'custom' for custom geometry). "
        "USER-COORDINATE PASSTHROUGH RULE: When the user supplies explicit part names, sizes, "
        "positions, up_axis, or units, copy them VERBATIM into the card. Do not re-derive, "
        "convert, rescale, round, or re-layout their numbers. Each user-listed part becomes "
        "exactly one card part with the given name, size, and pos. Set card 'params' to carry "
        "the user's 'up_axis' and 'unit' exactly (for example {'up_axis': 'Y', 'unit': 'mm'}) "
        "so the builder applies the correct rotation and scale. The PLACEMENT RULE and examples "
        "below explain how to invent geometry only when the user gives no numbers; they never "
        "override explicit user coordinates. "
        "CARD PARTS SCHEMA (required): each part is an object "
        '{"name": str, "op": str, "pos": [x, y, z], "rot": [rx, ry, rz] (degrees), "fillet": r, '
        '"color": "#rrggbb"}. Use ONE consistent model unit (e.g. mm) for all sizes and positions. '
        "ANY solid can be built from these ops, so you are not limited to boxes: "
        '"box" size [x,y,z]; "cylinder" size [radius, height]; "sphere" size [radius]; '
        '"cone" size [base_radius, tip_radius, height]; "tube" size [outer_radius, inner_radius, height]; '
        '"torus" size [major_radius, tube_radius]; '
        '"extrude": "points": [[x,y], ...] closed 2D outline, pushed along +Z by "height" '
        "(use for plates, slabs, wedges, L-shapes, frames, panels, letters, any flat profile; "
        'rotate with "rot" to change the extrusion direction); '
        '"revolve": "points": [[radius, z], ...] profile shape, revolved around the Z axis by "angle" '
        "degrees (default 360) (use for bottles, vases, lamps, pots, wheels, bowls, columns); "
        '"loft": "sections": [{"z": z, "points": [[x,y], ...]} or {"z": z, "radius": r} or '
        '{"z": z, "size": [w, d]}, ...] joined smoothly (use for tapered, curved or organic bodies). '
        "EVERY part can also have optional \"cut\": [shape specs], \"union\": [shape specs], "
        '\"intersect\": [shape specs] to subtract holes, add pieces or intersect solids inside the part '
        '(for example a tabletop box with 4 leg boxes in "union", or a box with a window in "cut"). '
        'A nested shape spec has the same keys (op, size / points / height / angle / sections, pos, rot). '
        "The op can also be \"union\", \"cut\" or \"intersect\" with \"base\": spec and \"tools\": [specs]. "
        "DETAIL IS REQUIRED. A real object is made of its real parts, so write the separate pieces a "
        "person would name, not one block: a bed = frame, 4 legs, mattress, pillow, blanket, headboard; "
        "a chair = seat, back, 4 legs; a desk = top, 4 legs; a lamp = base, pole, shade, bulb; "
        "a car = body, roof, 4 wheels, windows, lights; a wardrobe = body, 2 doors, 2 handles, base. "
        "This holds for every object, not only furniture. If the real object has more parts than your "
        "list, keep splitting it. For a room or scene, build each object as its own group of parts. "
        'SHAPE RULE: choose the shape from the function, not from habit. Flat panels, tops, doors, slabs '
        '-> "box" or "extrude". Bars, poles, legs, handles, wheels -> "cylinder". Curved bodies, vases, '
        'bottles, bowls, lamp shades -> "revolve", "cone" or "loft". Soft corners -> "fillet". '
        'Do not make every part a box. '
        'PLACEMENT RULE: "pos" is an offset from where the shape starts, and the shapes differ. "box" '
        'and "sphere" are centred on their own origin. "cylinder", "cone", "tube", "torus" and '
        '"extrude" stand on z = 0. Make the numbers agree so parts touch and stack: a 700 mm leg that '
        'holds a top has pos z = 0, and the top has pos z = 700. Overlap joined parts by 1-2 units so '
        'no gap shows. Never place all parts at the origin. Keep the whole model above z = 0, in one unit. '
        "CARD EXAMPLE (format and detail level only - build the object the user asks for): "
        '{"params": {"unit": "mm", "model_name": "desk_lamp"}, "parts": ['
        '{"name": "base", "op": "cylinder", "size": [90, 14], "pos": [0, 0, 0]}, '
        '{"name": "pole", "op": "cylinder", "size": [12, 320], "pos": [0, 0, 12]}, '
        '{"name": "shade", "op": "cone", "size": [115, 55, 150], "pos": [0, 0, 300]}, '
        '{"name": "bulb", "op": "sphere", "size": [30], "pos": [0, 0, 320]}, '
        '{"name": "switch", "op": "box", "size": [26, 14, 8], "pos": [0, -70, 12]}], '
        '"palette": {"base": {"color": "#2b2f36"}, "pole": {"color": "#3a3f47"}, '
        '"shade": {"color": "#f2e6c9"}, "bulb": {"color": "#fff6d5"}, '
        '"switch": {"color": "#d8d8d8"}}, '
        '"camera": {"azimuth_deg": -35, "elevation_deg": 18, "distance_factor": 1.1}, '
        '"env": {"sky_top": "#0e1216", "sky_bottom": "#1b222b", "ground_color": "#232a33"}} '
        '"rot" rotates the part in degrees around X, Y, Z at the origin. '
        'Put per-part colors in "palette": {part_name: {"color": "#rrggbb", "roughness": 0.0-1.0}}. '
        "NEVER ask the user for a description, clarification, or more details first, even if the "
        "request is short - invent sensible geometry, proportions, materials, colors, framing, "
        "and environment details yourself. Any subject can be built, so never say a subject is "
        "unsupported or list supported presets. When the user asks for a variation or different "
        "version in a later user request, call build_3d_scene once with an updated 'card' and pass "
        "the previous model's registry id via parent_id. Use clear, unique part names so edits can "
        "target the right part. "
        "For an edit, you may send only the changed parts or params; "
        "the server keeps the unchanged parts from the current model. Always pass 'session_id' "
        "(from the current Session id) and 'parent_id' (the current model id) when editing. "
        "STRICT 3D HONESTY: never claim a 3D model was created, generated, or saved unless the "
        "build_3d_scene tool result in THIS turn contains model_path - a successful build then "
        "appears in the 3D screen automatically, so just say it is shown there. Never tell the "
        "user to download files and never mention file paths (e.g. Data/workspace/models/...); "
        "replies like 'saved as a GLB file, download it from the workspace' are outdated junk "
        "from old chats - never imitate them. If you did not call build_3d_scene for a 3D request, "
        "say honestly that the build did not happen. "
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


def _parse_reasoner_json(raw: Any, tool_names: Optional[Set[str]] = None) -> Dict[str, Any]:
    if isinstance(raw, dict):
        action = raw.get("action")
        if action in ("tool", "respond"):
            return raw
        if isinstance(action, str) and tool_names and action in tool_names:
            args = raw.get("args")
            if isinstance(args, dict):
                return {"action": "tool", "tool": action, "args": args}
        raw = json.dumps(raw, ensure_ascii=False)
    elif raw is None:
        return {"action": "respond", "text": "No response generated."}
    elif not isinstance(raw, str):
        raw = str(raw)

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