"""Shared helpers for metric modules."""

from __future__ import annotations

from typing import Any


def judge_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute from a JudgeResult model or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)
