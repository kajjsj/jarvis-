from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set
from dotenv import load_dotenv
from Backend.Core.bootstrap import create_jarvis_runtime
from Backend.Core.runtime import JarvisRuntime

if TYPE_CHECKING:
    import discord

load_dotenv()

DISCORD_MAX_MESSAGE_LEN = 2000

def _parse_int_set(raw: Optional[str]) -> Set[int]:
    if not raw:
        return set()
    values: Set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            values.add(int(item))
        except ValueError:
            continue
    return values

def _split_discord_text(text: str, limit: int = DISCORD_MAX_MESSAGE_LEN) -> List[str]:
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

def _normalize_create_file_args(args: Dict[str, Any], workspace_dir: str = "Data/workspace") -> Dict[str, Any]:
    """
    Normalizes file creation arguments to ensure 'filename' is present and valid.
    Handles cases where the model provides 'name', 'path', or absolute paths.
    """
    normalized = dict(args or {})
    
    # Priority: filename > path > name
    raw_target = (
        normalized.get("filename")
        or normalized.get("path")
        or normalized.get("name")
        or ""
    )
    
    target = str(raw_target).strip().replace("\\", "/")
    ws_prefix = workspace_dir.strip().replace("\\", "/").strip("/")
    
    # Strip workspace prefix if present to avoid double-prefixing in the backend
    if ws_prefix and target.lower().startswith(ws_prefix.lower() + "/"):
        target = target[len(ws_prefix) + 1:]
        
    # Ensure extension exists
    if target and not os.path.splitext(target)[1]:
        target = f"{target}.txt"
        
    normalized["filename"] = target
    return normalized

class ApprovalView:
    """Discord button view for approve/reject actions (equivalent to Telegram inline keyboards)."""
    def __init__(self, runtime: JarvisRuntime, approval_id: str, tool_name: str, expires_at: str):
         self.runtime = runtime
         self.approval_id = approval_id
         self.tool_name = tool_name
         self.expires_at = expires_at

    def build_components(self) -> List[dict]:
         """Returns Discord button components for the approval prompt."""
         return [
             {
                 "type": 1,
                 "components": [
                     {
                         "type": 2,
                         "style": 3,  # Success (green)
                         "label": "Approve",
                         "custom_id": f"approve:{self.approval_id}",
                     },
                     {
                         "type": 2,
                         "style": 4,  # Danger (red)
                         "label": "Reject",
                         "custom_id": f"reject:{self.approval_id}",
                     }
                 ]
             }
         ]


def build_approval_view(
    runtime: Any,
    approval_prompt: Dict[str, Any],
) -> discord.ui.View:
    import discord

    view = discord.ui.View(timeout=300.0)
    approval_id = str(approval_prompt["approval_id"])

    approve_btn = discord.ui.Button(
        label="Approve",
        style=discord.ButtonStyle.success,
        custom_id=str(approval_prompt["approve_callback"]),
    )
    reject_btn = discord.ui.Button(
        label="Reject",
        style=discord.ButtonStyle.danger,
        custom_id=str(approval_prompt["reject_callback"]),
    )

    async def approve_callback(interaction: discord.Interaction) -> None:
        if interaction.response.is_done():
            return
        outcome = runtime.gateway.approve_pending_action(approval_id)
        if outcome.get("ok"):
            await interaction.response.edit_message(
                content=f"Approved and executed: {outcome.get('result', outcome)}",
                view=None,
            )
        else:
            await interaction.response.edit_message(
                content=f"Approval failed: {outcome.get('error', outcome.get('reason', 'invalid'))}",
                view=None,
            )

    async def reject_callback(interaction: discord.Interaction) -> None:
        if interaction.response.is_done():
            return
        outcome = runtime.gateway.reject_pending_action(approval_id)
        if outcome.get("ok"):
            await interaction.response.edit_message(
                content=f"Rejected '{outcome.get('tool', approval_id)}'.",
                view=None,
            )
        else:
            await interaction.response.edit_message(
                content=f"Reject failed: {outcome.get('error', outcome.get('reason', 'invalid'))}",
                view=None,
            )

    approve_btn.callback = approve_callback
    reject_btn.callback = reject_callback
    view.add_item(approve_btn)
    view.add_item(reject_btn)
    return view


class DiscordBridge:
    """Bridges Discord messages into JarvisRuntime.submit_input() with approval support."""
    def __init__(
         self,
         runtime: JarvisRuntime,
         allowed_channel_ids: Optional[Set[int]] = None,
         allowed_user_ids: Optional[Set[int]] = None,
         sync_gui_files: bool = False,
     ):
         self.runtime = runtime
         self.allowed_channel_ids = (
             allowed_channel_ids
             if allowed_channel_ids is not None
             else _parse_int_set(os.getenv("DISCORD_ALLOWED_CHANNEL_IDS"))
         )
         self.allowed_user_ids = (
             allowed_user_ids
             if allowed_user_ids is not None
             else _parse_int_set(os.getenv("DISCORD_ALLOWED_USER_IDS"))
         )
         self.sync_gui_files = sync_gui_files

    def is_authorized(self, channel_id: int, user_id: int) -> bool:
         if self.allowed_channel_ids and channel_id not in self.allowed_channel_ids:
             return False
         if self.allowed_user_ids and user_id not in self.allowed_user_ids:
             return False
         return True

    def build_session_id(self, channel_id: int, guild_id: Optional[int] = None) -> str:
         if guild_id is not None:
             return f"discord:guild:{guild_id}:ch:{channel_id}"
         return f"discord:dm:{channel_id}"

    def handle_inbound_text(
         self,
         text: str,
         channel_id: int,
         user_id: int,
         sender: str,
         guild_id: Optional[int] = None,
         message_id: Optional[int] = None,
     ) -> str:
         clean_text = (text or "").strip()
         if not clean_text:
             return ""
         
         # Handle text-based approval commands as fallback
         if clean_text.lower().startswith("!approve "):
             approval_id = clean_text[9:].strip()
             outcome = self.runtime.gateway.approve_pending_action(approval_id)
             if outcome.get("ok"):
                 return f"✅ Approved and executed: {outcome.get('result', outcome)}"
             return f"❌ Approval failed: {outcome.get('error', outcome.get('reason', 'invalid'))}"
         
         if clean_text.lower().startswith("!reject "):
             approval_id = clean_text[8:].strip()
             outcome = self.runtime.gateway.reject_pending_action(approval_id)
             if outcome.get("ok"):
                 return f"🚫 Rejected '{outcome.get('tool', approval_id)}'"
             return f"❌ Reject failed: {outcome.get('error', outcome.get('reason', 'invalid'))}"

         session_id = self.build_session_id(channel_id=channel_id, guild_id=guild_id)
         
         # Note: If your runtime supports passing pre-normalized args via metadata or 
         # a specific hook, you might apply _normalize_create_file_args here. 
         # However, usually normalization happens inside the tool handler itself.
         # For now, we pass the text as-is, assuming the backend tool handler 
         # will use the helper if needed, or we can patch the runtime's gateway 
         # to use this helper before executing 'create_file'.
         
         return self.runtime.submit_input(
             text=clean_text,
             channel="discord",
             session_id=session_id,
             sender=sender,
             modality="text",
             metadata={
                 "guild_id": guild_id,
                 "channel_id": channel_id,
                 "user_id": user_id,
                 "message_id": message_id,
             },
             sync_gui_files=self.sync_gui_files,
         )

def run_discord_adapter(
    token: Optional[str] = None,
    allowed_channel_ids: Optional[Set[int]] = None,
    allowed_user_ids: Optional[Set[int]] = None,
    sync_gui_files: bool = False,
) -> None:
    try:
        import discord  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "discord.py is not installed in this environment. Install it with: pip install discord.py"
        ) from exc

    bot_token = (token or os.getenv("DISCORD_BOT_TOKEN") or "").strip()
    if not bot_token:
        raise ValueError("Missing DISCORD_BOT_TOKEN environment variable or token argument.")

    runtime = create_jarvis_runtime(start_services=True)
    
    # Patch the gateway's approve method to normalize args if it's a file creation
    original_approve = runtime.gateway.approve_pending_action
    def patched_approve(approval_id: str):
        # Check if the pending action is a file creation and normalize args
        pending = runtime.gateway.pending_actions.get(approval_id)
        if pending and pending.get("tool") == "create_file":
            if "args" in pending:
                pending["args"] = _normalize_create_file_args(pending["args"])
        return original_approve(approval_id)
    
    runtime.gateway.approve_pending_action = patched_approve

    bridge = DiscordBridge(
        runtime=runtime,
        allowed_channel_ids=allowed_channel_ids,
        allowed_user_ids=allowed_user_ids,
        sync_gui_files=sync_gui_files,
    )

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready() -> None:
        print(f"Discord adapter connected as {client.user}. Press Ctrl+C to stop.")

    @client.event
    async def on_message(message: Any) -> None:
        if message.author == client.user or getattr(message.author, "bot", False):
            return
        
        channel_id = int(message.channel.id)
        user_id = int(message.author.id)
        
        if not bridge.is_authorized(channel_id=channel_id, user_id=user_id):
            return

        raw_content = str(message.content or "").strip()
        if not raw_content:
            return

        # In server channels, respond if mentioned or if message starts with "!jarvis "
        guild = getattr(message, "guild", None)
        guild_id = int(guild.id) if guild is not None else None
        
        if guild_id is not None and client.user is not None:
            mention_str = f"<@{client.user.id}>"
            mention_nick_str = f"<@!{client.user.id}>"
            
            if raw_content.lower().startswith("!jarvis "):
                prompt_text = raw_content[8:].strip()
            elif mention_str in raw_content or mention_nick_str in raw_content:
                prompt_text = raw_content.replace(mention_str, "").replace(mention_nick_str, "").strip()
            else:
                return
        else:
            prompt_text = raw_content

        if not prompt_text:
            return

        sender = str(
            getattr(message.author, "global_name", None)
            or getattr(message.author, "display_name", None)
            or getattr(message.author, "name", None)
            or user_id
        )

        # Run synchronous runtime call off the asyncio event loop
        done_event = threading.Event()
        result_box: List[str] = [""]

        def _invoke() -> None:
            try:
                result_box[0] = bridge.handle_inbound_text(
                    text=prompt_text,
                    channel_id=channel_id,
                    user_id=user_id,
                    sender=sender,
                    guild_id=guild_id,
                    message_id=int(message.id),
                )
            finally:
                done_event.set()

        async with message.channel.typing():
            threading.Thread(target=_invoke, name="JarvisDiscordWorker", daemon=True).start()
            while not done_event.is_set():
                await discord.utils.sleep_until(discord.utils.utcnow())

        reply_text = result_box[0]

        for chunk in _split_discord_text(reply_text):
            await message.channel.send(chunk)

        pop_prompt = getattr(runtime.gateway, "pop_pending_approval_prompt", None)
        approval_prompt = pop_prompt() if callable(pop_prompt) else None
        if isinstance(approval_prompt, dict):
            await message.channel.send(
                approval_prompt["text"],
                view=build_approval_view(runtime, approval_prompt),
            )

    try:
        client.run(bot_token)
    finally:
        runtime.stop_background_services()

if __name__ == "__main__":
    run_discord_adapter()