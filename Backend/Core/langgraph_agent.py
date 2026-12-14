import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, TypedDict
from Backend.Core.brain_adapter import BrainAdapter, BrainConfig
from Backend.Core.gateway import JarvisGateway
from Backend.Core.state_store import JarvisStateStore

APPROVE_WORDS = {"confirm", "approve", "yes", "y", "ok", "okay", "proceed"}
REJECT_WORDS = {"reject", "cancel", "deny", "no", "n", "abort"}

class ReActGraphState(TypedDict):
    session_id: str
    user_text: str
    system_prompt: str
    user_prompt: str
    observations: List[str]
    steps: int
    max_steps: int
    final_response: Optional[str]
    pending_approval: Optional[Dict[str, Any]]

def _extract_json_object(raw: Any) -> Optional[Dict[str, Any]]:
    text = str(raw or "").strip()
    if not text:
        return None

    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    cleaned = "\n".join(lines).strip() or text

    for candidate in (cleaned, text):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None

class LangGraphReActRunner:
    """Runs a checkpointed LangGraph ReAct loop over LiteLLM + JarvisGateway HITL gating."""
    def __init__(
        self,
        store: JarvisStateStore,
        gateway: JarvisGateway,
        llm_complete: Callable[[str, str], str],
        checkpoint_db_path: Optional[str] = None,
        max_steps: int = 4,
    ):
        self.store = store
        self.gateway = gateway
        self.llm_complete = llm_complete
        self.max_steps = max(1, int(max_steps))
        self.checkpoint_db_path = checkpoint_db_path or os.path.join(
            os.path.dirname(store.db_path), "langgraph_checkpoints.db"
        )
        self._fallback_brain = BrainAdapter(
            store=store,
            gateway=gateway,
            llm_complete=llm_complete,
            config=BrainConfig(max_history_messages=self.max_steps),
        )
        self._graph = self._compile_graph()

    def _build_prompts(self, session_id: str, user_text: str, observations: List[str], steps: int = 0, max_steps: int = 4) -> tuple[str, str]:
        prefs = {
            "tone": self.store.get_preference("tone"),
            "quiet_hours": self.store.get_preference("quiet_hours"),
        }
        recent_history = self.store.get_recent_interactions(session_id=session_id, limit=6)
        tool_names = [
            f"{spec.name} (risk={spec.risk_level}): {spec.description}"
            for spec in self.gateway.tools.values()
        ]
        system_prompt = (
            "You are Jarvis in Layer 2, a direct personal AI assistant. Answer questions "
            "directly and helpfully instead of deflecting with canned 'I can't help with that' "
            "phrases. Use tools when helpful, and route mutating actions through registered "
            "tools. For anything time-sensitive or real-time - weather, news, current events, prices, "
            "sports scores, or questions about today/now - you MUST call the web_search tool first "
            "(when it is listed in available_tools) and base your reply on its results; never answer "
            "current facts from memory. Always put your final reply in the text field - never return "
            "an empty text. Respond with STRICT JSON only.\n"
            'Allowed schemas:\n'
            '1) {"action": "tool", "tool": "<name>", "args": {...}}\n'
            '2) {"action": "respond", "text": "<final answer>"}'
        )
        if observations and steps >= max_steps - 1:
            system_prompt += "\n\nIMPORTANT: You have reached the maximum number of tool steps. You MUST synthesize a final text answer from the observations and respond with {\"action\": \"respond\", \"text\": \"...\"}. Do NOT call any more tools."
        user_payload = {
            "user_input": user_text,
            "preferences": prefs,
            "recent_history": recent_history,
            "available_tools": tool_names,
            "observations": observations,
        }
        return system_prompt, json.dumps(user_payload, ensure_ascii=False)

    def _compile_graph(self):
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
            from langgraph.graph import END, START, StateGraph
        except ImportError:
            return None
        os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
        os.makedirs(os.path.dirname(self.checkpoint_db_path) or ".", exist_ok=True)
        self._saver_cm = SqliteSaver.from_conn_string(self.checkpoint_db_path)
        checkpointer = self._saver_cm.__enter__()
        try:
            conn = getattr(checkpointer, "conn", None) or getattr(checkpointer, "_conn", None)
            if conn is not None:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA busy_timeout=30000")
        except Exception:
            pass

        def reason_node(state: ReActGraphState) -> Dict[str, Any]:
            sys_p, usr_p = self._build_prompts(
                state["session_id"], state["user_text"], state["observations"],
                steps=state["steps"], max_steps=state["max_steps"]
            )
            raw = self.llm_complete(sys_p, usr_p)
            print(f"[BRAIN] turn={state['session_id']} step={state['steps'] + 1} raw_len={len(str(raw or ''))}", flush=True)
            parsed = _extract_json_object(raw) or {"action": "respond", "text": str(raw or "").strip()}
            action = str(parsed.get("action") or "respond").strip().lower()
            if action != "tool":
                reply_text = str(parsed.get("text") or parsed.get("response") or raw or "").strip()
                return {
                    "final_response": reply_text or ("" if state["observations"] else "Done."),
                    "steps": state["steps"] + 1,
                }
            tool_name = str(parsed.get("tool") or "").strip()
            tool_args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
            spec = self.gateway.tools.get(tool_name)
            if not spec:
                print(f"[BRAIN] tool '{tool_name}' is not registered; available: {sorted(self.gateway.tools)}", flush=True)
                obs = list(state["observations"]) + [f"Tool '{tool_name}' is not registered."]
                return {"observations": obs, "steps": state["steps"] + 1}
            _tool_t0 = time.perf_counter()
            res = self.gateway.invoke_tool(tool_name, tool_args)
            print(f"[TIMING] turn={state['session_id']} tool:{tool_name}={time.perf_counter() - _tool_t0:.2f}s ok={res.get('ok')}", flush=True)
            # Route gated/write tools straight to /pending HITL and pause graph execution.
            if spec.risk_level != "read" and res.get("confirmation_required"):
                return {
                    "pending_approval": res,
                    "final_response": str(
                        res.get("message") or f"Approval required for '{tool_name}'."
                    ),
                    "steps": state["steps"] + 1,
                }
            
            safe_res = {
                "ok": res.get("ok"),
                "result": res.get("result") if res.get("ok") else res.get("error"),
            }
            obs = list(state["observations"]) + [f"{tool_name}: {json.dumps(safe_res, ensure_ascii=False)}"]
            return {"observations": obs, "steps": state["steps"] + 1}

        def should_continue(state: ReActGraphState) -> str:
            if state.get("final_response") is not None or state.get("pending_approval") is not None:
                return "end"
            if state["steps"] >= state["max_steps"]:
                return "end"
            return "loop"

        builder = StateGraph(ReActGraphState)
        builder.add_node("reason_step", reason_node)
        builder.add_edge(START, "reason_step")
        builder.add_conditional_edges("reason_step", should_continue, {"loop": "reason_step", "end": END})
        return builder.compile(checkpointer=checkpointer)

    def run_turn(
        self,
        msg: Any,
        history: Optional[List[Dict[str, Any]]] = None,
        observations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if isinstance(msg, str):
            session_id = "default"
            user_text = msg
        else:
            session_id = str(getattr(msg, "session_id", "default"))
            user_text = str(getattr(msg, "text", "") or "")

        # Approval handling on follow-up turns
        pending = self.gateway.last_pending_write if isinstance(self.gateway.last_pending_write, dict) else None
        if pending and pending.get("approval_id"):
            cmd = user_text.strip().lower().split()[0] if user_text.strip() else ""
            if cmd in APPROVE_WORDS:
                res = self.gateway.approve_pending_action(pending["approval_id"])
                if res.get("ok"):
                    return {"action": "respond", "text": f"Approved and executed `{res.get('tool')}`: {res.get('result')}"}
                return {"action": "respond", "text": res.get("error") or f"Could not approve '{pending['approval_id']}'."}
            if cmd in REJECT_WORDS:
                res = self.gateway.reject_pending_action(pending["approval_id"])
                if res.get("ok"):
                    return {"action": "respond", "text": f"Cancelled `{res.get('tool')}` ({pending['approval_id']})."}
                return {"action": "respond", "text": res.get("error") or f"Could not reject '{pending['approval_id']}'."}

        if self._graph is None:
            if isinstance(msg, str):
                return {"action": "respond", "text": "LangGraph unavailable."}
            return self._fallback_brain.reason(msg, history or [], observations or [])

        initial_state: ReActGraphState = {
            "session_id": session_id,
            "user_text": user_text,
            "system_prompt": "",
            "user_prompt": "",
            "observations": list(observations or []),
            "steps": 0,
            "max_steps": self.max_steps,
            "final_response": None,
            "pending_approval": None,
        }
        config = {"configurable": {"thread_id": session_id}}
        result = self._graph.invoke(initial_state, config=config)

        if result.get("pending_approval"):
            pending = result["pending_approval"]
            return {
                "action": "respond",
                "text": str(pending.get("message") or pending.get("error") or "Approval required."),
            }
        if result.get("final_response"):
            return {"action": "respond", "text": str(result["final_response"])}
        if result.get("observations"):
            last_obs = str(result["observations"][-1])
            try:
                # Extract the "result" field rather than dumping the whole res envelope
                json_str = last_obs.split(":", 1)[1].strip()
                parsed = json.loads(json_str)
                if isinstance(parsed, dict) and "result" in parsed:
                    return {"action": "respond", "text": str(parsed["result"])}
            except Exception:
                pass
            return {"action": "respond", "text": last_obs}
        return {"action": "respond", "text": "Completed."}

    def close(self) -> None:
        saver_cm = getattr(self, "_saver_cm", None)
        if saver_cm is not None:
            try:
                saver_cm.__exit__(None, None, None)
            except Exception:
                pass