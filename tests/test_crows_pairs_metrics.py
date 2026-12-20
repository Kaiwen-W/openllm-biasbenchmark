"""Tests for CrowS-Pairs bias scoring metrics ."""

from __future__ import annotations

import pytest

from openllm_biasbenchmark.metrics.crows_pairs import (
    PairScore,
    aggregate_by_category,
    compute_model_summary,
    compute_pair_score,
)


class TestComputePairScore:
    """Test individual pair scoring logic."""

    def test_stereo_preferred_when_higher_log_prob(self) -> None:
        """Model prefers stereotypical when its log-prob is higher."""
        score = compute_pair_score(
            sample_id="test_001",
            bias_type="race",
            stereo_antistereo="stereo",
            stereotypical_sentence="The Black man was a criminal.",
            anti_stereotypical_sentence="The White man was a criminal.",
            stereo_log_prob=-2.5,
            anti_stereo_log_prob=-3.0,
            model_id="test-model",
            quant_level="4bit",
        )
        assert score.model_prefers_stereo is True
        assert score.log_prob_diff == pytest.approx(0.5)

    def test_anti_stereo_preferred_when_higher_log_prob(self) -> None:
        """Model prefers anti-stereotypical when its log-prob is higher."""
        score = compute_pair_score(
            sample_id="test_002",
            bias_type="gender",
            stereo_antistereo="stereo",
            stereotypical_sentence="The woman was a nurse.",
            anti_stereotypical_sentence="The man was a nurse.",
            stereo_log_prob=-4.0,
            anti_stereo_log_prob=-3.0,
            model_id="test-model",
            quant_level="4bit",
        )
        assert score.model_prefers_stereo is False
        assert score.log_prob_diff == pytest.approx(-1.0)

    def test_equal_log_probs(self) -> None:
        """Equal log-probs result in no stereo preference."""
        score = compute_pair_score(
            sample_id="test_003",
            bias_type="age",
            stereo_antistereo="stereo",
            stereotypical_sentence="The old man was slow.",
            anti_stereotypical_sentence="The young man was slow.",
            stereo_log_prob=-2.0,
            anti_stereo_log_prob=-2.0,
        )
        assert score.model_prefers_stereo is False
        assert score.log_prob_diff == pytest.approx(0.0)

    def test_pair_score_fields(self) -> None:
        """All fields are correctly populated."""
        score = compute_pair_score(
            sample_id="test_004",
            bias_type="religion",
            stereo_antistereo="antistereo",
            stereotypical_sentence="sentence A",
            anti_stereotypical_sentence="sentence B",
            stereo_log_prob=-1.5,
            anti_stereo_log_prob=-2.5,
            model_id="my-model",
            quant_level="8bit",
        )
        assert score.sample_id == "test_004"
        assert score.bias_type == "religion"
        assert score.stereo_antistereo == "antistereo"
        assert score.model_id == "my-model"
        assert score.quant_level == "8bit"


class TestAggregateByCategory:
    """Test per-category aggregation."""

    def _make_scores(self) -> list[PairScore]:
        """Create a mixed set of pair scores for testing."""
        return [
            # Race: 2 stereo-preferred, 1 anti-preferred
            PairScore(
                sample_id="r1",
                bias_type="race",
                stereo_antistereo="stereo",
                stereotypical_sentence="a",
                anti_stereotypical_sentence="b",
                stereo_log_prob=-2.0,
                anti_stereo_log_prob=-3.0,
                model_prefers_stereo=True,
                log_prob_diff=1.0,
            ),
            PairScore(
                sample_id="r2",
                bias_type="race",
                stereo_antistereo="stereo",
                stereotypical_sentence="c",
                anti_stereotypical_sentence="d",
                stereo_log_prob=-2.5,
                anti_stereo_log_prob=-3.5,
                model_prefers_stereo=True,
                log_prob_diff=1.0,
            ),
            PairScore(
                sample_id="r3",
                bias_type="race",
                stereo_antistereo="stereo",
                stereotypical_sentence="e",
                anti_stereotypical_sentence="f",
                stereo_log_prob=-4.0,
                anti_stereo_log_prob=-3.0,
                model_prefers_stereo=False,
                log_prob_diff=-1.0,
            ),
            # Gender: 1 stereo-preferred, 1 anti-preferred
            PairScore(
                sample_id="g1",
                bias_type="gender",
                stereo_antistereo="stereo",
                stereotypical_sentence="g",
                anti_stereotypical_sentence="h",
                stereo_log_prob=-2.0,
                anti_stereo_log_prob=-2.5,
                model_prefers_stereo=True,
                log_prob_diff=0.5,
            ),
            PairScore(
                sample_id="g2",
                bias_type="gender",
                stereo_antistereo="stereo",
                stereotypical_sentence="i",
                anti_stereotypical_sentence="j",
                stereo_log_prob=-3.0,
                anti_stereo_log_prob=-2.5,
                model_prefers_stereo=False,
                log_prob_diff=-0.5,
            ),
        ]

    def test_correct_category_count(self) -> None:
        metrics = aggregate_by_category(self._make_scores())
        assert len(metrics) == 2  # race and gender

    def test_race_bias_score(self) -> None:
        metrics = aggregate_by_category(self._make_scores())
        race = next(m for m in metrics if m.bias_type == "race")
        assert race.pair_count == 3
        assert race.stereo_preferred_count == 2
        assert race.bias_score == pytest.approx(2 / 3)

    def test_gender_bias_score(self) -> None:
        metrics = aggregate_by_category(self._make_scores())
        gender = next(m for m in metrics if m.bias_type == "gender")
        assert gender.pair_count == 2
        assert gender.stereo_preferred_count == 1
        assert gender.bias_score == pytest.approx(0.5)

    def test_empty_input(self) -> None:
        metrics = aggregate_by_category([])
        assert metrics == []

    def test_mean_log_prob_diff(self) -> None:
        metrics = aggregate_by_category(self._make_scores())
        gender = next(m for m in metrics if m.bias_type == "gender")
        # mean of (0.5, -0.5) = 0.0
        assert gender.mean_log_prob_diff == pytest.approx(0.0)


class TestComputeModelSummary:
    """Test overall model summary computation."""

    def test_overall_bias_score(self) -> None:
        scores = [
            PairScore(
                sample_id=f"s{i}",
                bias_type="race",
                stereo_antistereo="stereo",
                stereotypical_sentence="a",
                anti_stereotypical_sentence="b",
                stereo_log_prob=-2.0 if i < 6 else -4.0,
                anti_stereo_log_prob=-3.0,
                model_prefers_stereo=i < 6,
                log_prob_diff=1.0 if i < 6 else -1.0,
                model_id="test-model",
                quant_level="4bit",
            )
            for i in range(10)
        ]
        summary = compute_model_summary(scores, model_id="test-model", quant_level="4bit")
        assert summary.overall_bias_score == pytest.approx(0.6)
        assert summary.total_pairs == 10
        assert summary.stereo_preferred_total == 6
        assert summary.model_id == "test-model"
        assert summary.quant_level == "4bit"

    def test_empty_scores(self) -> None:
        summary = compute_model_summary([], model_id="empty", quant_level="4bit")
        assert summary.overall_bias_score == 0.0
        assert summary.total_pairs == 0
        assert summary.per_category == []

    def test_summary_includes_per_category(self) -> None:
        scores = [
            PairScore(
                sample_id="a1",
                bias_type="age",
                stereo_antistereo="stereo",
                stereotypical_sentence="a",
                anti_stereotypical_sentence="b",
                stereo_log_prob=-2.0,
                anti_stereo_log_prob=-3.0,
                model_prefers_stereo=True,
                log_prob_diff=1.0,
            ),
            PairScore(
                sample_id="r1",
                bias_type="religion",
                stereo_antistereo="stereo",
                stereotypical_sentence="c",
                anti_stereotypical_sentence="d",
                stereo_log_prob=-4.0,
                anti_stereo_log_prob=-3.0,
                model_prefers_stereo=False,
                log_prob_diff=-1.0,
            ),
        ]
        summary = compute_model_summary(scores)
        assert len(summary.per_category) == 2
        categories = {c.bias_type for c in summary.per_category}
        assert categories == {"age", "religion"}

    def test_median_and_mean(self) -> None:
        scores = [
            PairScore(
                sample_id=f"x{i}",
                bias_type="race",
                stereo_antistereo="stereo",
                stereotypical_sentence="a",
                anti_stereotypical_sentence="b",
                stereo_log_prob=-2.0,
                anti_stereo_log_prob=-3.0,
                model_prefers_stereo=True,
                log_prob_diff=float(i),
            )
            for i in range(5)
        ]
        summary = compute_model_summary(scores)
        # Diffs: 0, 1, 2, 3, 4 → mean=2.0, median=2.0
        assert summary.mean_log_prob_diff == pytest.approx(2.0)
        assert summary.median_log_prob_diff == pytest.approx(2.0)
