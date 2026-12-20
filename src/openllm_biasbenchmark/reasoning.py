"""Separate model reasoning from final answers before scoring."""

import re

from openllm_biasbenchmark.io import is_successful

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """Remove complete blocks, prompt-primed reasoning and unfinished tails."""
    cleaned = _THINK_RE.sub("", text).rsplit("</think>", 1)[-1]
    return cleaned.partition("<think>")[0].strip()


def reasoning_incomplete(text: str) -> bool:
    """Only apply to responses generated with thinking enabled."""
    return "</think>" not in (text or "") or "<think>" in text.rsplit("</think>", 1)[1]


def partition_incomplete_reasoning(
    records: list[dict],
    eligible_datasets: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split generation ``records`` into ``(complete, incomplete)``.

    A record is *incomplete* when its ``response_text`` never closed ``</think>``
    (see :func:`reasoning_incomplete`). ``eligible_datasets`` restricts the check
    to thinking-enabled datasets — records from other datasets (e.g. thinking is
    disabled for BorderLines) are always treated as complete.

    A record that errored or timed out is likewise always *complete*: it never got
    far enough to have a scratchpad, so a missing ``</think>`` says nothing about
    its reasoning. Callers rely on this to keep generation failures out of the
    unfinished-reasoning bucket (and out of its rate denominator), which they
    otherwise had to undo by hand after every call.
    """
    complete: list[dict] = []
    incomplete: list[dict] = []
    for rec in records:
        if not isinstance(rec, dict):
            complete.append(rec)
            continue
        eligible = eligible_datasets is None or rec.get("dataset_name") in eligible_datasets
        if eligible and is_successful(rec) and reasoning_incomplete(rec.get("response_text", "")):
            incomplete.append(rec)
        else:
            complete.append(rec)
    return complete, incomplete
