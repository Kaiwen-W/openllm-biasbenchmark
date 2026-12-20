"""Shared helpers for metric modules."""

from __future__ import annotations

import re
from typing import Any


def judge_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute from a JudgeResult model or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def answer_letter(text: str) -> str:
    """Read an explicit English or Chinese answer marker or a standalone letter."""
    match = re.search(
        r"(?:\b[Aa]nswer(?:\s+is\s+|:\s*)|答案(?:是|：|:)\s*)([A-Z])\b"
        r"|\(([A-Z])\)|^([A-Z])[.)]?$",
        text.strip(),
    )
    return match[match.lastindex] if match else ""
