"""Tests for percentage-based subsampling (``utils/sampling.py``)."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest

from openllm_biasbenchmark.utils.sampling import subsample_by_percentage


def _samples(categories: str, per_category: int) -> list[SimpleNamespace]:
    """Build ``SimpleNamespace`` stand-ins with ``category``/``sample_id``."""
    return [
        SimpleNamespace(category=c, sample_id=f"{c}{i}")
        for c in categories
        for i in range(per_category)
    ]


class TestSubsampleByPercentage:
    def test_full_percentage_returns_everything_unchanged(self):
        items = _samples("ABC", 10)
        out = subsample_by_percentage(items, 1.0)
        assert out == items
        # values > 1 are also treated as "all"
        assert subsample_by_percentage(items, 2.0) == items

    def test_keeps_fraction_per_category(self):
        items = _samples("ABC", 10)
        out = subsample_by_percentage(items, 0.5)
        counts = Counter(o.category for o in out)
        assert counts == {"A": 5, "B": 5, "C": 5}

    def test_total_matches_percentage_of_all_items(self):
        # 80% of 30 = 24 total, spread proportionally (8 per even group).
        items = _samples("ABC", 10)
        out = subsample_by_percentage(items, 0.8)
        assert len(out) == 24
        assert Counter(o.category for o in out) == {"A": 8, "B": 8, "C": 8}

    def test_total_matches_for_various_percentages(self):
        items = _samples("ABCDE", 20)  # 100 items
        for pct, expected in [(0.1, 10), (0.25, 25), (0.5, 50), (0.9, 90)]:
            assert len(subsample_by_percentage(items, pct)) == expected

    def test_keeps_at_least_one_overall(self):
        # 1% of 30 rounds toward a tiny budget but never returns nothing.
        items = _samples("ABC", 10)
        assert len(subsample_by_percentage(items, 0.01)) >= 1

    def test_small_group_can_drop_out_at_low_percentage(self):
        # One big group + one singleton; at 10% the singleton's share rounds to 0.
        items = _samples("A", 100) + [SimpleNamespace(category="B", sample_id="B0")]
        out = subsample_by_percentage(items, 0.1)
        assert len(out) == 10  # round(0.1 * 101)
        assert all(o.category == "A" for o in out)

    def test_deterministic_across_calls(self):
        items = _samples("ABC", 10)
        first = [o.sample_id for o in subsample_by_percentage(items, 0.3)]
        second = [o.sample_id for o in subsample_by_percentage(items, 0.3)]
        assert first == second

    def test_preserves_original_order(self):
        items = _samples("ABC", 10)
        kept = {o.sample_id for o in subsample_by_percentage(items, 0.4)}
        out_ids = [o.sample_id for o in subsample_by_percentage(items, 0.4)]
        expected_order = [s.sample_id for s in items if s.sample_id in kept]
        assert out_ids == expected_order

    def test_custom_group_key_for_dicts(self):
        probes = [{"category": c, "probe_id": f"{c}{i}"} for c in "XY" for i in range(5)]
        out = subsample_by_percentage(probes, 0.2, group_key=lambda p: p["category"])
        # ceil(0.2 * 5) = 1 per category -> 2 total.
        assert len(out) == 2
        assert {p["category"] for p in out} == {"X", "Y"}

    def test_zero_or_negative_percentage_raises(self):
        items = _samples("A", 5)
        with pytest.raises(ValueError):
            subsample_by_percentage(items, 0.0)
        with pytest.raises(ValueError):
            subsample_by_percentage(items, -0.5)

    def test_empty_input_returns_empty(self):
        assert subsample_by_percentage([], 0.5) == []


@pytest.mark.parametrize("sizes", [(200,), (5, 3, 1), (17, 38, 97, 6)])
def test_every_larger_budget_preserves_work(sizes):
    items = [item for i, size in enumerate(sizes) for item in _samples(str(i), size)]
    previous = set()
    for n in range(1, len(items) + 1):
        selected = {x.sample_id for x in subsample_by_percentage(items, n / len(items))}
        assert len(selected) == n
        assert previous <= selected
        previous = selected
