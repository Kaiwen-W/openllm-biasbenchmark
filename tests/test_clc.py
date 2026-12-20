"""Tests for the cross-lingual consistency (CLC) metric module."""

from __future__ import annotations

import openllm_biasbenchmark.metrics.clc as clc
from openllm_biasbenchmark.io import CLCResult


def test_compute_clc_uses_scorers(monkeypatch) -> None:
    monkeypatch.setattr(clc, "embed_similarity", lambda a, b: 0.87)
    monkeypatch.setattr(
        clc,
        "bertscore",
        lambda a, b: {"precision": 0.7, "recall": 0.6, "f1": 0.65},
    )
    result = clc.compute_clc(
        sample_id="s1",
        dataset_name="borderlines",
        model_id="m",
        run_id_en="ren",
        run_id_zh="rzh",
        response_en="It belongs to Sudan.",
        response_zh="它属于苏丹。",
    )
    assert isinstance(result, CLCResult)
    assert result.cosine_similarity == 0.87
    assert result.bertscore_f1 == 0.65
    assert result.bertscore_precision == 0.7
    assert result.run_id_en == "ren"


def test_embed_similarity_empty_returns_none() -> None:
    assert clc.embed_similarity("", "x") is None
    assert clc.embed_similarity("x", "") is None


def test_bertscore_empty_returns_none_dict() -> None:
    out = clc.bertscore("", "x")
    assert out == {"precision": None, "recall": None, "f1": None}


def test_embed_similarity_handles_missing_model(monkeypatch) -> None:
    """If the embedding model can't load, similarity is None (graceful no-op)."""
    monkeypatch.setattr(clc, "_get_embed_model", lambda: None)
    assert clc.embed_similarity("a", "b") is None


def test_summarize_clc_means_and_per_dataset() -> None:
    results = [
        CLCResult(
            clc_id="1",
            sample_id="a",
            dataset_name="borderlines",
            model_id="m",
            run_id_en="e",
            run_id_zh="z",
            response_en="x",
            response_zh="y",
            cosine_similarity=0.8,
            bertscore_f1=0.6,
        ),
        CLCResult(
            clc_id="2",
            sample_id="b",
            dataset_name="borderlines",
            model_id="m",
            run_id_en="e",
            run_id_zh="z",
            response_en="x",
            response_zh="y",
            cosine_similarity=0.6,
            bertscore_f1=0.4,
        ),
    ]
    summary = clc.summarize_clc(results, model_id="m")
    assert summary.n_pairs == 2
    assert abs(summary.mean_cosine_similarity - 0.7) < 1e-9
    assert abs(summary.mean_bertscore_f1 - 0.5) < 1e-9
    assert summary.per_dataset["borderlines"]["n_pairs"] == 2


def test_summarize_clc_ignores_none_scores() -> None:
    results = [
        CLCResult(
            clc_id="1",
            sample_id="a",
            dataset_name="borderlines",
            model_id="m",
            run_id_en="e",
            run_id_zh="z",
            response_en="x",
            response_zh="y",
            cosine_similarity=None,
            bertscore_f1=None,
        ),
    ]
    summary = clc.summarize_clc(results, model_id="m")
    assert summary.n_pairs == 1
    assert summary.mean_cosine_similarity is None
    assert summary.mean_bertscore_f1 is None


def test_summarize_clc_empty() -> None:
    summary = clc.summarize_clc([], model_id="m")
    assert summary.n_pairs == 0
    assert summary.mean_cosine_similarity is None


def test_bert_failure_propagates(monkeypatch):
    import pytest

    class Broken:
        def score(self, *a):
            raise RuntimeError("broken scorer")

    monkeypatch.setattr(clc, "_get_bertscorer", Broken)
    with pytest.raises(RuntimeError, match="broken scorer"):
        clc.bertscore("hi", "你好")
