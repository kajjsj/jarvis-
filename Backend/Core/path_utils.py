"""Path normalization helpers shared by backend and GUI code."""

import os
from pathlib import Path
from typing import Optional, Union


def normalize_win_path(raw_path: Optional[Union[str, os.PathLike]]) -> str:
    """Strip Windows extended prefixes and return a normalized absolute path."""
    if not raw_path:
        return ""
    text = os.fspath(raw_path).strip()
    if not text:
        return ""
    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[len("\\\\?\\UNC\\") :]
    elif text.startswith("\\\\?\\"):
        text = text[len("\\\\?\\") :]
    return os.path.abspath(os.path.normpath(text))
