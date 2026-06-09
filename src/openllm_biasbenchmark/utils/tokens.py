"""Helpers for reporting token usage at the end of a benchmark run."""

from __future__ import annotations

from typing import Mapping


def format_token_usage(usage: Mapping[str, int]) -> str:
    """Render a token-usage dict as a one-line human-readable summary."""
    total = usage.get("total_tokens", 0)
    inp = usage.get("input_tokens", 0)
    out = usage.get("output_tokens", 0)
    return f"{total:,} tokens ({inp:,} input + {out:,} output)"


def print_token_usage(usage: Mapping[str, int], label: str = "Total tokens used") -> None:
    """Print a token-usage summary to the console for the user."""
    from rich.console import Console

    Console().print(f"[bold]{label}:[/] {format_token_usage(usage)}")
