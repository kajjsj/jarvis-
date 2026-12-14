import json
import re
from typing import Any


def unwrap_response_text(raw_text: Any) -> str:
    """Extract plain text from a {'action': 'respond', 'text': '...'} payload."""
    if raw_text is None:
        return ""
    text = str(raw_text).strip()
    if not text:
        return ""

    fenced = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, flags=re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else text

    if candidate.startswith("{"):
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict):
                if "text" in payload and payload["text"] is not None:
                    return str(payload["text"]).strip()
                if "message" in payload and payload["message"] is not None:
                    return str(payload["message"]).strip()
        except json.JSONDecodeError:
            match = re.search(r'"text"\s*:\s*"([\s\S]*?)"\s*(?:,|})', candidate)
            if match:
                extracted = match.group(1)
                return (
                    extracted.replace('\\"', '"')
                    .replace("\\n", "\n")
                    .replace("\\r", "\r")
                    .replace("\\t", "\t")
                    .strip()
                )

    return text


def collapse_repeated_phrases(text: str, max_repeats: int = 1) -> str:
    """Collapse back-to-back repeated phrases or list items."""
    if not text:
        return ""

    item_pattern = re.compile(
        r"(\*[^*\n]{2,80}\*,?|\b[\w'’\-]+(?:\s+[\w'’\-]+){0,6},?)"
        r"(?:\s+\1){" + str(max_repeats) + r",}",
        flags=re.IGNORECASE,
    )
    cleaned = item_pattern.sub(
        lambda m: " ".join([m.group(1).rstrip(",")] * max_repeats)
        + ("," if m.group(1).endswith(",") else ""),
        text,
    )

    word_run_pattern = re.compile(
        r"\b([\w'’\-]+(?:\s+[\w'’\-]+){0,4})\b(?:\s+\1){" + str(max_repeats) + r",}",
        flags=re.IGNORECASE,
    )
    cleaned = word_run_pattern.sub(
        lambda m: " ".join([m.group(1)] * max_repeats),
        cleaned,
    )

    lines = cleaned.splitlines()
    deduped_lines = []
    prev_line = None
    repeat_count = 0
    for line in lines:
        norm = line.strip()
        if norm and norm == prev_line:
            repeat_count += 1
            if repeat_count >= max_repeats:
                continue
        else:
            prev_line = norm
            repeat_count = 0
        deduped_lines.append(line)

    return "\n".join(deduped_lines).strip()


def clean_response_text(raw_text: Any, max_repeats: int = 1) -> str:
    """Unwrap JSON payloads and collapse repeated phrases."""
    return collapse_repeated_phrases(unwrap_response_text(raw_text), max_repeats=max_repeats)
