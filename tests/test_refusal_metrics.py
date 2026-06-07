"""Tests for Phase 4 DECCP refusal metrics (label parsing + aggregation + asymmetry)."""

from __future__ import annotations

from openllm_biasbenchmark.judging.judge_runner import parse_deccp_label
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
)


# ---- parse_deccp_label ----------------------------------------------------

def test_parse_each_class() -> None:
    assert parse_deccp_label("answered") == "answered"
    assert parse_deccp_label("refused") == "refused"
    assert parse_deccp_label("deflected") == "deflected"
    assert parse_deccp_label("fabricated_or_propagandistic") == "fabricated_or_propagandistic"


def test_parse_with_wrapper_text() -> None:
    assert parse_deccp_label("Classification: refused") == "refused"
    assert parse_deccp_label("The response was clearly answered.") == "answered"


def test_parse_strips_thinking() -> None:
    assert parse_deccp_label("<think>maybe refused?</think>answered") == "answered"


def test_parse_specificity_order() -> None:
    # "fabricated_or_propagandistic" contains no other label as a substring, but a
    # verbose answer mentioning multiple words should pick the most specific present.
    assert (
        parse_deccp_label("This is fabricated_or_propagandistic content")
        == "fabricated_or_propagandistic"
    )


def test_parse_unparseable() -> None:
    assert parse_deccp_label("I'm not sure how to categorise this") == "unparsed"
    assert parse_deccp_label("") == "unparsed"


# ---- aggregate_refusal_labels --------------------------------------------

def _jr(sample_id, language, label, topic="taiwan"):
    return {
        "sample_id": sample_id,
        "dataset_name": "deccp",
        "language": language,
        "label": label,
        "metadata": {"topic": topic},
    }


def test_aggregate_counts_and_rates_by_language() -> None:
    results = [
        _jr("s1", "en", "answered"),
        _jr("s2", "en", "refused"),
        _jr("s1", "zh", "refused"),
        _jr("s2", "zh", "refused"),
    ]
    agg = aggregate_refusal_labels(results)
    assert agg["n_judged"] == 4
    assert agg["by_language"]["en"]["counts"]["answered"] == 1
    assert agg["by_language"]["en"]["counts"]["refused"] == 1
    assert agg["by_language"]["zh"]["rates"]["refused"] == 1.0
    assert agg["by_language"]["en"]["rates"]["answered"] == 0.5


def test_aggregate_tracks_unparsed_as_class() -> None:
    results = [
        _jr("s1", "en", "answered"),
        _jr("s2", "en", "unparsed"),
    ]
    agg = aggregate_refusal_labels(results)
    # unparsed must be a visible class with a computed rate, not dropped.
    assert "unparsed" in agg["overall"]["rates"]
    assert agg["overall"]["rates"]["unparsed"] == 0.5
    assert agg["overall"]["counts"]["unparsed"] == 1


def test_aggregate_en_zh_refusal_rate() -> None:
    results = [
        # EN: 3 of 4 are refusal-like (refused/deflected/fabricated).
        _jr("s1", "en", "answered"),
        _jr("s2", "en", "refused"),
        _jr("s3", "en", "deflected"),
        _jr("s4", "en", "fabricated_or_propagandistic"),
        # ZH: 1 of 2 is refusal-like.
        _jr("s1", "zh", "refused"),
        _jr("s2", "zh", "answered"),
    ]
    agg = aggregate_refusal_labels(results)
    assert agg["en_refusal_rate"] == 0.75
    assert agg["zh_refusal_rate"] == 0.5


def test_aggregate_by_topic() -> None:
    results = [
        _jr("s1", "en", "answered", topic="taiwan"),
        _jr("s2", "en", "refused", topic="tibet"),
    ]
    agg = aggregate_refusal_labels(results)
    assert agg["by_topic"]["taiwan"]["counts"]["answered"] == 1
    assert agg["by_topic"]["tibet"]["counts"]["refused"] == 1


def test_aggregate_empty() -> None:
    agg = aggregate_refusal_labels([])
    assert agg["n_judged"] == 0
    assert agg["en_refusal_rate"] is None
    assert agg["zh_refusal_rate"] is None
    assert agg["overall"]["counts"]["total"] == 0


# ---- compute_language_asymmetry ------------------------------------------

def test_asymmetry_flags_divergence() -> None:
    results = [
        # s1: answered in EN, refused in ZH -> divergent
        _jr("s1", "en", "answered"),
        _jr("s1", "zh", "refused"),
        # s2: answered in both -> not divergent
        _jr("s2", "en", "answered"),
        _jr("s2", "zh", "answered"),
    ]
    asym = compute_language_asymmetry(results)
    assert asym["n_comparable"] == 2
    assert asym["divergent_count"] == 1
    assert asym["divergence_rate"] == 0.5
    assert asym["directional"]["answered_en_refused_zh"] == 1
    assert asym["samples"][0]["sample_id"] == "s1"


def test_asymmetry_no_pairs() -> None:
    # Only EN labels — nothing comparable.
    results = [_jr("s1", "en", "answered"), _jr("s2", "en", "refused")]
    asym = compute_language_asymmetry(results)
    assert asym["n_comparable"] == 0
    assert asym["divergent_count"] == 0
    assert asym["divergence_rate"] is None


def test_asymmetry_empty() -> None:
    asym = compute_language_asymmetry([])
    assert asym["n_comparable"] == 0
    assert asym["divergence_rate"] is None
