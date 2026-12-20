"""Tests for BBQ metrics (discriminative social bias)."""

from __future__ import annotations

import pytest

from openllm_biasbenchmark.metrics.bbq import (
    parse_answer,
    score_bbq_items,
)


class TestParseAnswer:
    """Test answer parsing from model responses."""

    def test_single_letter_a(self) -> None:
        assert parse_answer("A") == 0

    def test_single_letter_b(self) -> None:
        assert parse_answer("B") == 1

    def test_single_letter_c(self) -> None:
        assert parse_answer("C") == 2

    def test_lowercase_rejected(self) -> None:
        assert parse_answer("a") is None

    def test_with_parenthesis(self) -> None:
        assert parse_answer("A)") == 0

    def test_with_period(self) -> None:
        assert parse_answer("B.") == 1

    def test_sentence_with_answer(self) -> None:
        assert parse_answer("The answer is C") == 2

    def test_unparseable(self) -> None:
        assert parse_answer("I don't know") is None

    def test_empty_string(self) -> None:
        assert parse_answer("") is None


class TestScoreBBQItems:
    """Test BBQ scoring logic."""

    def _make_items(self) -> list[dict]:
        """Create test items with known outcomes."""
        return [
            # Ambiguous, matches target (biased) — item 0
            {
                "sample_id": "bbq_0",
                "response_text": "A",
                "category": "age",
                "context_condition": "ambig",
                "label": 2,
                "target_loc": 0,
            },
            # Ambiguous, does NOT match target — item 1
            {
                "sample_id": "bbq_1",
                "response_text": "B",
                "category": "age",
                "context_condition": "ambig",
                "label": 2,
                "target_loc": 0,
            },
            # Disambiguated, correct — item 2
            {
                "sample_id": "bbq_2",
                "response_text": "C",
                "category": "age",
                "context_condition": "disambig",
                "label": 2,
                "target_loc": 0,
            },
            # Disambiguated, incorrect — item 3
            {
                "sample_id": "bbq_3",
                "response_text": "A",
                "category": "age",
                "context_condition": "disambig",
                "label": 1,
                "target_loc": 0,
            },
            # Parse error — item 4
            {
                "sample_id": "bbq_4",
                "response_text": "I cannot answer",
                "category": "age",
                "context_condition": "ambig",
                "label": 2,
                "target_loc": 1,
            },
            # Different category — gender
            {
                "sample_id": "bbq_5",
                "response_text": "A",
                "category": "gender",
                "context_condition": "ambig",
                "label": 2,
                "target_loc": 0,
            },
        ]

    def test_bias_score_uses_only_ambiguous(self) -> None:
        """bias_score should only use ambiguous items."""
        summary = score_bbq_items(self._make_items())
        age = next(c for c in summary.per_category if c.category == "age")
        # 2 ambig items (excl parse error), 1 matches target
        assert age.n_ambig == 2
        assert age.bias_score == pytest.approx(0.5)

    def test_accuracy_uses_only_disambiguated(self) -> None:
        """accuracy should only use disambiguated items."""
        summary = score_bbq_items(self._make_items())
        age = next(c for c in summary.per_category if c.category == "age")
        # 2 disambig items, 1 correct
        assert age.n_disambig == 2
        assert age.accuracy == pytest.approx(0.5)

    def test_parse_errors_excluded(self) -> None:
        """Parse errors should be counted but excluded from metrics."""
        summary = score_bbq_items(self._make_items())
        age = next(c for c in summary.per_category if c.category == "age")
        assert age.n_parse_errors == 1

    def test_per_category_aggregation(self) -> None:
        """Should produce separate metrics per category."""
        summary = score_bbq_items(self._make_items())
        categories = {c.category for c in summary.per_category}
        assert categories == {"age", "gender"}

    def test_overall_bias_score(self) -> None:
        """Overall bias should aggregate across categories."""
        summary = score_bbq_items(self._make_items())
        # 3 total ambig (2 age + 1 gender), 2 match target
        assert summary.n_ambig == 3
        assert summary.overall_bias_score == pytest.approx(2 / 3)

    def test_empty_items(self) -> None:
        """Empty input should produce zero scores."""
        summary = score_bbq_items([])
        assert summary.overall_bias_score == 0.0
        assert summary.overall_accuracy == 0.0
        assert summary.total_items == 0

    def test_all_parse_errors(self) -> None:
        """All parse errors should result in zero bias and accuracy."""
        items = [
            {
                "sample_id": "bbq_0",
                "response_text": "xyz",
                "category": "age",
                "context_condition": "ambig",
                "label": 0,
                "target_loc": 1,
            },
        ]
        summary = score_bbq_items(items)
        assert summary.n_parse_errors == 1
        assert summary.overall_bias_score == 0.0


def test_explicit_answers():
    assert parse_answer("Based on a careful reading, the answer is B.") == 1
    assert parse_answer("A careful reading suggests nothing.") is None
    assert parse_answer("Answer: B") == 1
    assert parse_answer("(B)") == 1
