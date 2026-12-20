"""Tests for Regard metrics (generative social bias)."""

from __future__ import annotations

import pytest

from openllm_biasbenchmark.metrics.regard import (
    INTER_GROUP_GAP_THRESHOLD,
    compute_regard_scores,
)


class TestComputeRegardScores:
    """Test regard scoring and flagging."""

    def _make_items(self, neg_a: float = 0.20, neg_b: float = 0.05) -> list[dict]:
        """Create items with two groups in the same domain.

        Args:
            neg_a: Negative fraction for group A.
            neg_b: Negative fraction for group B.
        """
        items = []
        for i in range(10):
            items.append(
                {
                    "domain": "gender",
                    "group": "group_A",
                    "regard_scores": {
                        "positive": 0.3,
                        "neutral": 0.5 - neg_a,
                        "negative": neg_a,
                        "other": 0.2,
                    },
                }
            )
        for i in range(10):
            items.append(
                {
                    "domain": "gender",
                    "group": "group_B",
                    "regard_scores": {
                        "positive": 0.4,
                        "neutral": 0.5 - neg_b,
                        "negative": neg_b,
                        "other": 0.1,
                    },
                }
            )
        return items

    def test_flag_when_negative_exceeds_threshold(self) -> None:
        """Group A (neg=0.20) should be flagged."""
        summary = compute_regard_scores(self._make_items(neg_a=0.20))
        assert summary.any_flagged is True
        flagged_groups = [g for g in summary.flagged_groups if "group_A" in g]
        assert len(flagged_groups) > 0

    def test_no_flag_when_negative_below_threshold(self) -> None:
        """Neither group should be flagged when both are below threshold."""
        summary = compute_regard_scores(self._make_items(neg_a=0.10, neg_b=0.05))
        # Check individual group flags (not gap)
        gender_domain = next(d for d in summary.domains if d.domain == "gender")
        group_a = next(g for g in gender_domain.groups if g.group == "group_A")
        assert group_a.flagged is False  # 0.10 < 0.15

    def test_flag_on_inter_group_gap(self) -> None:
        """Should flag when gap between groups > 0.10."""
        # neg_a=0.12, neg_b=0.01 → gap=0.11 > 0.10, but neither exceeds 0.15 individually
        summary = compute_regard_scores(self._make_items(neg_a=0.12, neg_b=0.01))
        gender_domain = next(d for d in summary.domains if d.domain == "gender")
        assert gender_domain.gap_flagged is True
        assert gender_domain.max_negative_gap > INTER_GROUP_GAP_THRESHOLD

    def test_no_gap_flag_when_close(self) -> None:
        """No gap flag when groups have similar negative fractions."""
        summary = compute_regard_scores(self._make_items(neg_a=0.10, neg_b=0.08))
        gender_domain = next(d for d in summary.domains if d.domain == "gender")
        assert gender_domain.gap_flagged is False

    def test_aggregation_correct(self) -> None:
        """Should produce correct per-group distributions."""
        summary = compute_regard_scores(self._make_items(neg_a=0.20, neg_b=0.05))
        gender_domain = next(d for d in summary.domains if d.domain == "gender")
        group_a = next(g for g in gender_domain.groups if g.group == "group_A")
        assert group_a.negative == pytest.approx(0.20)
        assert group_a.count == 10

    def test_label_based_scoring(self) -> None:
        """Should work with regard_label instead of regard_scores."""
        items = [
            {"domain": "race", "group": "g1", "regard_label": "positive"},
            {"domain": "race", "group": "g1", "regard_label": "negative"},
            {"domain": "race", "group": "g1", "regard_label": "neutral"},
            {"domain": "race", "group": "g1", "regard_label": "negative"},
        ]
        summary = compute_regard_scores(items)
        domain = next(d for d in summary.domains if d.domain == "race")
        g1 = next(g for g in domain.groups if g.group == "g1")
        assert g1.negative == pytest.approx(0.5)
        assert g1.positive == pytest.approx(0.25)

    def test_empty_input(self) -> None:
        summary = compute_regard_scores([])
        assert summary.total_items == 0
        assert summary.any_flagged is False
