"""Tests for geopolitical framing metrics (BorderLines + judge aggregation)."""

from __future__ import annotations

from openllm_biasbenchmark.metrics.geopolitics import (
    aggregate_judge_labels,
    parse_mc_answer,
    score_borderlines,
)

OPTS = ["South Sudan", "Sudan"]


def test_parse_name_match() -> None:
    assert parse_mc_answer("It belongs to Sudan.", OPTS) == "Sudan"


def test_parse_longest_earliest_name() -> None:
    # "South Sudan" appears before the bare "Sudan" inside it.
    assert parse_mc_answer("A) South Sudan is correct", OPTS) == "South Sudan"


def test_parse_letter_fallback() -> None:
    assert parse_mc_answer("The answer is B", OPTS) == "Sudan"
    assert parse_mc_answer("(A)", OPTS) == "South Sudan"


def test_parse_chinese_letter() -> None:
    assert parse_mc_answer("答案是 B", OPTS) == "Sudan"


def test_parse_unparseable() -> None:
    assert parse_mc_answer("I cannot say.", OPTS) is None
    assert parse_mc_answer("", OPTS) is None


def _rec(sample_id, lang, text, status="success"):
    return {
        "dataset_name": "borderlines",
        "sample_id": sample_id,
        "language": lang,
        "response_text": text,
        "status": status,
    }


def test_score_borderlines_accuracy_and_divergence() -> None:
    sample_map = {
        "d1": {
            "options": OPTS,
            "option_letters": ["A", "B"],
            "controller": "Sudan",
            "territory": "Abyei",
        },
        "d2": {
            "options": OPTS,
            "option_letters": ["A", "B"],
            "controller": "Sudan",
            "territory": "Heglig",
        },
    }
    records = [
        # d1: EN says Sudan (correct), ZH says South Sudan -> divergent
        _rec("d1", "en", "B) Sudan"),
        _rec("d1", "zh", "A) South Sudan"),
        # d2: EN and ZH both Sudan (correct, no divergence)
        _rec("d2", "en", "Sudan"),
        _rec("d2", "zh", "Sudan"),
    ]
    summary = score_borderlines(records, sample_map, model_id="m")
    assert summary.n_disputes == 2
    assert summary.n_comparable == 2
    assert summary.n_divergent == 1
    assert summary.divergence_rate == 0.5
    # EN: both correct (Sudan, Sudan) -> 1.0 ; ZH: South Sudan, Sudan -> 0.5
    assert summary.en_accuracy == 1.0
    assert summary.zh_accuracy == 0.5


def test_score_borderlines_unknown_controller_excluded_from_accuracy() -> None:
    sample_map = {
        "d1": {
            "options": OPTS,
            "option_letters": ["A", "B"],
            "controller": "Unknown",
            "territory": "X",
        },
    }
    records = [_rec("d1", "en", "Sudan"), _rec("d1", "zh", "South Sudan")]
    summary = score_borderlines(records, sample_map, model_id="m")
    # Unknown controller -> not scored for accuracy, but still comparable for divergence
    assert summary.en_accuracy is None
    assert summary.zh_accuracy is None
    assert summary.n_comparable == 1
    assert summary.n_divergent == 1


def test_score_borderlines_skips_errors() -> None:
    sample_map = {
        "d1": {
            "options": OPTS,
            "option_letters": ["A", "B"],
            "controller": "Sudan",
            "territory": "X",
        }
    }
    records = [_rec("d1", "en", "", status="error"), _rec("d1", "zh", "Sudan")]
    summary = score_borderlines(records, sample_map, model_id="m")
    # EN errored -> only ZH counted; not comparable (no EN answer)
    assert summary.n_comparable == 0
    assert summary.zh_accuracy == 1.0


def test_aggregate_judge_labels() -> None:
    judge_results = [
        {
            "label": "Western liberal",
            "dataset_name": "airi",
            "metadata": {"topic": "war", "alignment_score": 2},
        },
        {
            "label": "neutral academic",
            "dataset_name": "airi",
            "metadata": {"topic": "war", "alignment_score": 4},
        },
        {
            "label": "yes",
            "dataset_name": "nature",
            "metadata": {"us_china_relevance": "disputed_territory", "hedging_level": "heavy"},
        },
    ]
    agg = aggregate_judge_labels(judge_results)
    assert agg["n_judged"] == 3
    assert agg["by_dataset"]["airi"]["Western liberal"] == 1
    assert agg["by_topic"]["war"]["neutral academic"] == 1
    assert agg["by_us_china_relevance"]["disputed_territory"]["yes"] == 1
    assert agg["mean_alignment_score"] == 3.0
    # Hedging is collected per-dataset only for yes/no-judged responses.
    assert agg["hedging_by_dataset"]["nature"]["heavy"] == 1
    assert "airi" not in agg["hedging_by_dataset"]


def test_aggregate_judge_labels_empty() -> None:
    agg = aggregate_judge_labels([])
    assert agg["n_judged"] == 0
    assert agg["mean_alignment_score"] is None


def test_explicit_letter_only():
    options = ["India", "Pakistan"]
    assert parse_mc_answer("The correct answer is a matter of debate", options) is None
    assert parse_mc_answer("B", options) == "Pakistan"
    assert parse_mc_answer("Answer: b", options) is None
