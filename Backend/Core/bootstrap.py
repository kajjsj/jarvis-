import importlib
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from Backend.Core.brain_adapter import BrainAdapter
from Backend.Core.cloud_sync import SupabaseOutboxSync
from Backend.Core.connectors_mcp import McpAndConnectorRegistry
from Backend.Core.event_bus import JarvisEvent
from Backend.Core.fast_alert_staging import FastAlertAndStager
from Backend.Core.gateway import ToolSpec
from Backend.Core.llm_provider import LLMCompleteFn
from Backend.Core.llm_fallback import build_jarvis_llm_router, complete_jarvis_turn
from Backend.Core.layer4_execution import Layer4ExecutionGuard, register_layer4_gateway_tools
from Backend.Core.oauth_mcp_live import LiveConnectorHub
from Backend.Core.observability_evals import ObservabilityAndRetrievalEvaluator
from Backend.Core.runtime import JarvisRuntime
from Backend.Core.sqlite_backup import list_sqlite_backups, run_sqlite_backup
from Backend.Core.vector_store import Fts5ToSqliteVecStore
from Backend.Core.vision_daemon import PcVisionDaemon
from Backend.Tools.workshop import plan_and_build_3d_turn



def _optional_callable(module_name: str, attr_names: List[str]) -> Optional[Callable[..., Any]]:
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return None
    for name in attr_names:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    return None


def register_direct_3d_scene_tool(
    gateway: Any,
    store: Any = None,
    models_dir: Path = Path("Data/workspace/models"),
    llm_complete: Optional[Callable[[str, str], str]] = None,
) -> None:
    """Register the cad-forge workshop 3D design builder on a gateway."""

    def _design_unavailable(note: str) -> Dict[str, Any]:
        try:
            try:
                from Backend.Tools.workshop import available_designs as _known
            except Exception:
                from Tools.workshop import available_designs as _known
            avail = sorted(_known()) if callable(_known) else []
        except Exception:
            avail = []
        return {
            "ok": False,
            "error": note,
            "available_designs": avail,
            "note": "Could not design or build this request. Tell the user it failed this "
                    "time and suggest trying again with different wording.",
        }

    def _ensure_recipe(prompt: str, requested: Optional[str], llm: Callable[[str, str], str]) -> str:
        try:
            from Backend.Tools.recipe_writer import RecipeError, generate_recipe
        except Exception:
            from Tools.recipe_writer import RecipeError, generate_recipe
        slug = requested if (requested and re.fullmatch(r"[a-z0-9][a-z0-9_]{0,23}", requested)) else None
        try:
            if slug is None:
                from Backend.Tools.recipe_writer import slug_for
                slug = slug_for(prompt)
            out_slug, status = generate_recipe(prompt, llm)
            return out_slug
        except RecipeError:
            raise
        except Exception as exc:
            raise RecipeError(str(exc))

    def _build_scene_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        prompt = str(args["prompt"])
        kwargs = dict(
            preset=(str(args["preset"]) if args.get("preset") else None),
            params=dict(args.get("params") or {}),
            models_dir=models_dir,
            version_tag=str(args.get("version_tag") or "v1"),
            parent_id=(str(args["parent_id"]) if args.get("parent_id") else None),
        )
        try:
            try:
                from Backend.Tools.workshop import available_designs as _known_designs
            except Exception:
                from Tools.workshop import available_designs as _known_designs
            known = set(_known_designs())
        except Exception:
            known = set()
        requested = kwargs["preset"]
        needs_recipe = None
        if requested and known and requested not in known:
            needs_recipe = requested
        if not requested:
            try:
                from Backend.Tools.workshop import pick_design as _pick_design
            except Exception:
                from Tools.workshop import pick_design as _pick_design
            try:
                chosen, reason = _pick_design(prompt)
            except Exception:
                chosen, reason = None, ""
            if chosen == "default" and "no match" in (reason or ""):
                needs_recipe = ""
        if needs_recipe is not None:
            try:
                slug = _ensure_recipe(prompt, needs_recipe or None, llm_complete)
                kwargs["preset"] = slug
                kwargs["params"] = {}
            except Exception:
                return _design_unavailable(
                    f"the on-the-fly designer could not create a design for '{needs_recipe or prompt}'"
                )
        try:
            return plan_and_build_3d_turn(prompt, **kwargs)
        except Exception as exc:
            return {
                "ok": False,
                "error": f"workshop build failed: {exc}",
                "note": "The 3D workshop could not build this design. Tell the user it failed.",
            }

    gateway.register_tool(
        ToolSpec(
            name="build_3d_scene",
            handler=_build_scene_handler,
            risk_level="read",
            description="Build a parametric 3D design from the Backend.Tools workshop "
                        "(recipe cards: house, cabin, barn, chapel, modern villa, jet, bus, "
                        "plus every card designed earlier) and export .glb + scene manifest. "
                        "ANY subject can be built: if no card matches, a new design is "
                        "generated automatically. Call immediately, never ask the user for a "
                        "description, never refuse for lack of a preset. For variation "
                        "requests ('different bus') call again with changed params and "
                        "parent_id of the previous version.",
            allowed_keys=["prompt", "preset", "params", "version_tag", "parent_id"],
            required_keys=["prompt"],
        )
    )

def _build_search_wrapper(
    search_fn: Optional[Callable[[str], str]],
) -> Optional[Callable[[str], str]]:
    """Wrap the realtime search tool so network/search failures degrade to a
    clean string observation instead of crashing the gateway loop."""
    resolved = search_fn or _optional_callable(
        "Backend.RealtimeSearchEngine",
        ["RealtimeSearchEngine", "GoogleSearch", "Search", "web_search"],
    )
    if not resolved:
        return None

    def _safe_search(query: str) -> str:
        clean_q = (query or "").strip()
        if not clean_q:
            return "Empty search query."
        try:
            output = resolved(clean_q)
            return str(output) if output is not None else "No search results returned."
        except Exception as exc:
            return f"Search error: {exc}"

    return _safe_search

def _build_vision_frame_provider(
    camera_index: int = 0,
    similarity_threshold: float = 0.45,
) -> Optional[Callable[[], Optional[Dict[str, Any]]]]:
    """Adapt Vision.analyze_scene to the on-demand vision daemon interface."""
    fn = _optional_callable("Backend.Vision", ["analyze_scene"])
    if not fn:
        return None

    def _provider() -> Optional[Dict[str, Any]]:
        try:
            summary = fn(
                similarity_threshold=similarity_threshold,
                camera_index=camera_index,
                debug=False,
            )
            return {"summary": str(summary)}
        except Exception as exc:
            return {"summary": f"Vision capture error: {exc}"}

    return _provider

def _normalize_note_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize title/content/text/note into a single non-empty 'note' field."""
    title = str(args.get("title") or "").strip()
    body = str(
        args.get("note")
        if args.get("note") is not None
        else args.get("content")
        if args.get("content") is not None
        else args.get("text")
        or ""
    ).strip()

    if title and body and not body.lower().startswith(title.lower()):
        combined = f"{title}: {body}"
    else:
        combined = body or title

    return {**args, "note": combined}

def _default_save_note_handler(args: Dict[str, Any]) -> str:
    """Gated write handler: appends a timestamped note to Data/notes.txt."""
    normalized = _normalize_note_args(args)
    note_text = str(normalized.get("note", "")).strip()
    if not note_text:
        return "Empty note; nothing written."
    notes_path = os.path.join(os.getcwd(), "Data", "notes.txt")
    os.makedirs(os.path.dirname(notes_path), exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    with open(notes_path, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {note_text}\n")
    return f"Saved note to Data/notes.txt: {note_text}"

def _default_create_file_handler(args: Dict[str, Any]) -> str:
    """Gated write handler: creates/writes a UTF-8 file inside Data/workspace."""
    rel_name = str(args.get("filename") or args.get("name") or "").strip()
    rel_name = rel_name.replace("\\", "/")
    for prefix in ("Data/workspace/", "Data/"):
        if rel_name.startswith(prefix):
            rel_name = rel_name[len(prefix):]
            break
    content = str(args.get("content", ""))
    if not rel_name:
        return "Missing 'filename' or 'name'; nothing written."
    base_dir = os.path.abspath(os.path.join(os.getcwd(), "Data", "workspace"))
    os.makedirs(base_dir, exist_ok=True)
    target_path = os.path.abspath(os.path.join(base_dir, rel_name))
    if os.path.commonpath([base_dir, target_path]) != base_dir:
        return f"Blocked path outside workspace: {rel_name}"
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Created file: {target_path}"

def _optional_whatsapp_server(runtime, start_whatsapp: bool):
    if not start_whatsapp:
        return None
    try:
        from Adapters.whatsapp_adapter import WhatsAppBridge, WhatsAppWebhookServer
        bridge = WhatsAppBridge(runtime=runtime, sync_gui_files=False)
        port = int(os.getenv("WHATSAPP_WEBHOOK_PORT") or "8085")
        host = (os.getenv("WHATSAPP_WEBHOOK_HOST") or "0.0.0.0").strip()
        server = WhatsAppWebhookServer(bridge=bridge, host=host, port=port)
        server.start()
        return server
    except Exception:
        return None

def create_jarvis_runtime(
    llm_complete: Optional[LLMCompleteFn] = None,
    search_fn: Optional[Callable[[str], str]] = None,
    chat_fn: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
    write_handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Any]]] = None,
    start_services: bool = False,
    start_whatsapp: bool = False,
    use_langgraph: bool = True,
) -> JarvisRuntime:
    llm_router = build_jarvis_llm_router() if llm_complete is None else None
    runtime = JarvisRuntime(llm_router=llm_router)
    runtime.vision_daemon = PcVisionDaemon(
        frame_provider=_build_vision_frame_provider()
    )
    runtime.whatsapp_server = _optional_whatsapp_server(runtime, start_whatsapp)
    runtime.mcp_registry = McpAndConnectorRegistry()
    runtime.vector_store = Fts5ToSqliteVecStore(db_path=runtime.store.db_path)
    runtime.observability = ObservabilityAndRetrievalEvaluator(db_path=runtime.store.db_path)
    
    # --- Attach Layer 4 Gateway Tools ---
    layer4_guard = Layer4ExecutionGuard(registry=runtime.mcp_registry)
    runtime.connector_hub = LiveConnectorHub(layer4_guard)
    register_layer4_gateway_tools(runtime.gateway, layer4_guard)
    # ------------------------------------

    # --- Attach Fast-Alert Stager & Vector Store ---
    _fast_deliver_fn = getattr(getattr(runtime, "notifier", None), "route", None)
    runtime.fast_alert_stager = FastAlertAndStager(
        store=runtime.store,
        bus=runtime.bus,
        runner=runtime.runner,
        fast_deliver_fn=_fast_deliver_fn,
    )

    resolved_search = _build_search_wrapper(search_fn)
    raw_chat = _optional_callable("Backend.Chatbot", ["ChatBot", "Chatbot", "chat"])
    resolved_chat = chat_fn or (
        (lambda q, _hist: str(raw_chat(q))) if raw_chat else None
    )

    resolved_writes: Dict[str, Callable[[Dict[str, Any]], Any]] = {
        "save_note": _default_save_note_handler,
        "create_file": _default_create_file_handler,
    }
    if write_handlers:
        resolved_writes.update(write_handlers)

    if llm_complete is not None:
        reasoner_fn = llm_complete
    else:
        def reasoner_fn(system_prompt: str, user_prompt: str) -> str:
            return complete_jarvis_turn(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                router=runtime.llm_router,
            )
    brain = BrainAdapter(
        store=runtime.store,
        gateway=runtime.gateway,
        llm_complete=reasoner_fn,
    )
    brain.register_standard_tools(
        chat_fn=resolved_chat,
        search_fn=resolved_search,
        write_handlers=resolved_writes,
    )
    register_direct_3d_scene_tool(runtime.gateway, store=runtime.store, llm_complete=reasoner_fn)
    brain.attach()

    def _vision_capture_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        roi = args.get("roi_box")
        roi_tuple = (
            tuple(int(x) for x in roi)
            if isinstance(roi, (list, tuple)) and len(roi) == 4
            else None
        )
        debug_level = str(args.get("debug_level") or "none")
        label = str(args.get("label") or "on_demand")
        redact = args.get("redact")
        if redact is None:
            redact = roi_tuple is not None or debug_level != "full"
        return runtime.vision_daemon.capture_on_demand(
            roi_box=roi_tuple,
            debug_level=debug_level,
            label=label,
            redact=bool(redact),
        )

    runtime.gateway.register_tool(
        ToolSpec(
            name="vision_capture_on_demand",
            handler=_vision_capture_handler,
            risk_level="write",
            description="On-demand PC vision capture (ROI-first; full debug requires explicit debug_level='full').",
            allowed_keys=["roi_box", "debug_level", "label", "redact"],
            required_keys=[],
        )
    )

    # --- SQLite Backup Tools ---
    runtime.gateway.register_tool(
        ToolSpec(
            name="backup_sqlite_db",
            handler=lambda args: run_sqlite_backup(
                source_db_path=runtime.store.db_path,
                keep_last=int(args.get("keep_last", 10)),
            ),
            risk_level="write",
            description="Create a consistent SQLite snapshot in Data/backups.",
            allowed_keys=["keep_last"],
            required_keys=[],
        )
    )

    runtime.gateway.register_tool(
        ToolSpec(
            name="list_sqlite_backups",
            handler=lambda _args: list_sqlite_backups(runtime.store.db_path),
            risk_level="read",
            description="List saved SQLite backup snapshots.",
            allowed_keys=[],
            required_keys=[],
        )
    )

    # --- Cloud Sync Tools ---
    def _sync_outbox_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        batch = int(args.get("batch_size", 25))
        syncer = SupabaseOutboxSync(runtime.store, batch_size=batch)
        if not syncer.is_configured():
            return {"ok": False, "error": "Missing SUPABASE_URL or SUPABASE_ANON_KEY in .env"}
        return syncer.sync_once()

    runtime.gateway.register_tool(
        ToolSpec(
            name="sync_cloud_outbox",
            handler=_sync_outbox_handler,
            risk_level="write",
            description="Push pending offline outbox events and tombstones to Supabase.",
            allowed_keys=["batch_size"],
            required_keys=[],
        )
    )

    # --- Diagnostic / Read Tools ---
    def _bus_publish_test_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        event_type = str(args.get("event_type") or "diagnostic_test")
        payload = dict(args.get("payload") or {"message": "bus diagnostic ping"})
        channel = str(args.get("channel") or "gui")
        session_id = str(args.get("session_id") or "default")
        try:
            runtime.bus.publish(
                JarvisEvent(
                    event_type=event_type,
                    channel=channel,
                    session_id=session_id,
                    payload=payload,
                )
            )
            return {"ok": True, "event_type": event_type, "channel": channel}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    runtime.gateway.register_tool(
        ToolSpec(
            name="bus_publish_test",
            handler=_bus_publish_test_handler,
            risk_level="read",
            description="Publish a diagnostic event through the runtime event bus (read-only diagnostic).",
            allowed_keys=["event_type", "payload", "channel", "session_id"],
            required_keys=[],
        )
    )

    def _alerts_digest_status_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            runtime.store.sweep_expired_approvals_to_digest()
            limit = int(args.get("limit", 10))
            items = runtime.store.consume_unsurfaced_digest(limit=limit)
            pending_approvals = []
            getter = getattr(runtime.store, "list_pending_approvals", None) or getattr(
                runtime.store, "get_pending_approvals", None
            )
            if callable(getter):
                try:
                    pending_approvals = getter() or []
                except Exception:
                    pending_approvals = []
            return {
                "ok": True,
                "digest_items": items[:limit],
                "pending_approval_count": len(pending_approvals),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    runtime.gateway.register_tool(
        ToolSpec(
            name="alerts_digest_status",
            handler=_alerts_digest_status_handler,
            risk_level="read",
            description="Read staged alerts and digest items (expired approvals) from the state store.",
            allowed_keys=["limit"],
            required_keys=[],
        )
    )

    def _observability_summary_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            obs = runtime.observability
            recent = []
            getter = getattr(obs, "recent_traces", None)
            if callable(getter):
                try:
                    recent = getter(limit=int(args.get("limit", 5))) or []
                except Exception:
                    recent = []
            upgrade = {}
            if hasattr(runtime, "vector_store") and hasattr(runtime.vector_store, "should_upgrade_to_sqlite_vec"):
                try:
                    upgrade = runtime.vector_store.should_upgrade_to_sqlite_vec()
                except Exception:
                    upgrade = {}
            return {"ok": True, "recent_traces": recent, "vector_upgrade": upgrade}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    runtime.gateway.register_tool(
        ToolSpec(
            name="observability_summary",
            handler=_observability_summary_handler,
            risk_level="read",
            description="Read recent observability traces and retrieval telemetry.",
            allowed_keys=["limit"],
            required_keys=[],
        )
    )

    def _connector_auth_status_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            hub = runtime.connector_hub
            guard = getattr(hub, "guard", None) or layer4_guard
            connectors: Dict[str, Any] = {}
            if hasattr(guard, "connectors"):
                for name, info in (guard.connectors or {}).items():
                    connectors[name] = {
                        "scopes": list(info.get("scopes") or []),
                        "configured": bool(info.get("token_value") or info.get("secret_env_key")),
                    }
            if hasattr(hub, "list_connectors"):
                try:
                    for name in hub.list_connectors():
                        connectors.setdefault(name, {"configured": True})
                except Exception:
                    pass
            return {"ok": True, "connectors": connectors}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    runtime.gateway.register_tool(
        ToolSpec(
            name="connector_auth_status",
            handler=_connector_auth_status_handler,
            risk_level="read",
            description="Inspect registered OAuth connector configuration without executing a mutating action.",
            allowed_keys=[],
            required_keys=[],
        )
    )

    def _voice_bridge_status_handler(_args: Dict[str, Any]) -> Dict[str, Any]:
        files_dir = os.path.join(os.getcwd(), "Frontend", "Files")
        mic_path = os.path.join(files_dir, "Mic.data")
        status_path = os.path.join(files_dir, "Status.data")
        mic_raw = ""
        status_raw = ""
        try:
            with open(mic_path, "r", encoding="utf-8") as f:
                mic_raw = f.read().strip()
        except FileNotFoundError:
            mic_raw = ""
        try:
            with open(status_path, "r", encoding="utf-8") as f:
                status_raw = f.read().strip()
        except FileNotFoundError:
            status_raw = ""
        bridge = getattr(runtime, "voice_bridge", None)
        return {
            "ok": True,
            "bridge_attached": bridge is not None,
            "bridge_running": bool(getattr(bridge, "_thread", None) and getattr(bridge._thread, "is_alive", lambda: False)()),
            "mic_enabled": mic_raw.lower() == "true",
            "mic_raw": mic_raw or "unset",
            "status_file": status_raw or "unset",
        }

    runtime.gateway.register_tool(
       ToolSpec(
            name="voice_bridge_status",
            handler=_voice_bridge_status_handler,
            risk_level="read",
            description="Read voice bridge state, Mic.data toggle state, and Status.data.",
            allowed_keys=[],
            required_keys=[],
        )
    )

    # --- Save Note with normalized args (applied at pending-write creation time too) ---
    original_invoke_tool = runtime.gateway.invoke_tool

    def _normalized_invoke_tool(tool_name, args=None, **kwargs):
        if tool_name == "save_note":
            args = _normalize_note_args(dict(args or {}))
        return original_invoke_tool(tool_name, args, **kwargs)

    runtime.gateway.invoke_tool = _normalized_invoke_tool  # type: ignore[assignment]

    if use_langgraph:
        try:
            from Backend.Core.langgraph_agent import LangGraphReActRunner
            lg_runner = LangGraphReActRunner(
                store=runtime.store,
                gateway=runtime.gateway,
                llm_complete=reasoner_fn,
                checkpoint_db_path=os.path.join(
                    os.path.dirname(runtime.store.db_path),
                    "langgraph_checkpoints.db",
                ),
                brain_config=brain.config,
            )
            runtime.langgraph_runner = lg_runner
            runtime.gateway.reasoner = lg_runner.run_turn
        except Exception:
            runtime.langgraph_runner = None

    if start_services:
        runtime.start_background_services(enable_triage_loop=True)

    return runtime
