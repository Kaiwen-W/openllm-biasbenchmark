"""Percentage-based subsampling for fast benchmark runs.

Every benchmark CLI command exposes ``--percentage-questions`` so an evaluation
can be capped to a fraction of all available questions (e.g. ``0.1`` = 10%)
instead of taking hours. The fraction is applied *per stratification group*
(per BBQ config, per BOLD group, per category, per dataset, …) so every category
stays represented even at a small percentage.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


def subsample_by_percentage(
    items: Sequence[T],
    percentage: float,
    *,
    group_key: Callable[[T], str] | None = None,
    seed: int = 42,
) -> list[T]:
    """Keep a deterministic ``percentage`` of all ``items``, spread across groups.

    The number kept equals ``round(percentage * len(items))`` (at least 1 for a
    non-empty input), so ``0.8`` really means "80% of all the questions". Within
    that budget, each group's share is allocated proportionally via the
    largest-remainder method, so the stratification (per BBQ config, per BOLD
    group, …) is preserved as closely as the rounding allows. A small group whose
    proportional share rounds to zero may drop out entirely at low percentages.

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

    # Largest-remainder allocation: floor each group's exact share, then hand the
    # remaining budget to the groups with the largest fractional parts.
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for group_name, idxs in grouped.items():
        exact = percentage * len(idxs)
        base = math.floor(exact)
        quotas[group_name] = base
        allocated += base
        remainders.append((exact - base, group_name))

    target = max(1, round(percentage * n_total))
    remainders.sort(key=lambda r: r[0], reverse=True)
    for i in range(target - allocated):
        quotas[remainders[i][1]] += 1

    keep: set[int] = set()
    for group_name, idxs in grouped.items():
        q = quotas[group_name]
        if q <= 0:
            continue
        if q >= len(idxs):
            keep.update(idxs)
            continue
        rng = random.Random(f"{seed}:{group_name}")
        keep.update(rng.sample(idxs, q))

    return [item for idx, item in enumerate(items) if idx in keep]


def _default_category_key(item: Any) -> str:
    """Group by an item's ``category`` attribute (``""`` when absent/None)."""
    return getattr(item, "category", "") or ""
