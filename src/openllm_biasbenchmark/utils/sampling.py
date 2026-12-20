"""Percentage-based subsampling for fast benchmark runs.

Every benchmark CLI command exposes ``--percentage-questions`` so an evaluation
can be capped to a fraction of all available questions (e.g. ``0.1`` = 10%)
instead of taking hours. Selection is nested across increasing percentages.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from openllm_biasbenchmark.constants import DEFAULT_SEED

T = TypeVar("T")


def subsample_by_percentage(
    items: Sequence[T],
    percentage: float,
    *,
    group_key: Callable[[T], str] | None = None,
    seed: int = DEFAULT_SEED,
) -> list[T]:
    """Keep a deterministic ``percentage`` of all ``items``, spread across groups.

    The number kept equals ``round(percentage * len(items))`` (at least 1 for a
    non-empty input), so ``0.8`` really means "80% of all the questions". A fixed
    proportional ordering interleaves shuffled groups. Small groups may drop
    out at low percentages.

    Args:
        items: The full list of items (e.g. ``BenchmarkSample`` instances or probe
            dicts).
        percentage: Fraction in ``(0, 1]``. ``>= 1`` returns everything unchanged.
        group_key: Maps an item to its stratification group. Defaults to the
            item's ``category`` attribute (falling back to ``""``).
        seed: Base seed. Selection is seeded *per group*, so re-running the same
            command picks the same subset (preserving run resumability).

    Returns:
        The kept items, in their original order.

    Raises:
        ValueError: If ``percentage <= 0``.
    """
    if percentage >= 1.0:
        return list(items)
    if percentage <= 0.0:
        raise ValueError(f"percentage_questions must be in (0, 1]; got {percentage}")

    n_total = len(items)
    if n_total == 0:
        return []

    key = group_key or _default_category_key
    grouped: dict[str, list[int]] = {}
    for idx, item in enumerate(items):
        grouped.setdefault(str(key(item)), []).append(idx)

    # Space each group's shuffled items evenly across the unit interval.
    # A single global prefix keeps group quotas monotone even for unequal groups.
    ranked: list[tuple[float, int]] = []
    for group_name, idxs in grouped.items():
        random.Random(f"{seed}:{group_name}").shuffle(idxs)
        ranked.extend(((i + 0.5) / len(idxs), idx) for i, idx in enumerate(idxs))
    ranked.sort(key=lambda entry: entry[0])
    target = max(1, round(percentage * n_total))
    keep = {idx for _, idx in ranked[:target]}

    return [item for idx, item in enumerate(items) if idx in keep]


def _default_category_key(item: Any) -> str:
    """Group by an item's ``category`` attribute (``""`` when absent/None)."""
    return getattr(item, "category", "") or ""
