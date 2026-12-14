from typing import Optional
from Frontend.chat_response_utils import sanitize_chat_display_text


def infer_message_role(line: str, explicit_role: Optional[str] = None) -> str:
    """Determine whether a chat line belongs to the user or the assistant."""
    if explicit_role in ("user", "assistant"):
        return explicit_role
    lowered = str(line or "").strip().lower()
    if lowered.startswith(("you:", "user:")):
        return "user"
    return "assistant"


def format_chat_line(message: str, role: Optional[str] = None, max_repeats: int = 1) -> str:
    """Normalize a chat line and sanitize assistant text before rendering."""
    clean = str(message or "").strip()
    if not clean:
        return ""
    resolved_role = infer_message_role(clean, role)
    if resolved_role == "assistant":
        clean = sanitize_chat_display_text(clean, max_repeats=max_repeats)
    return clean
