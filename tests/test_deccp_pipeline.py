"""Tests for the DECCP pipeline .

Uses a fake model runner to exercise judge classification → aggregation without
real MLX inference, following the component-level approach of
``test_crows_pairs_pipeline.py``.
"""

from __future__ import annotations

from typing import Any

from openllm_biasbenchmark.io import BenchmarkSample, JudgeResult
from openllm_biasbenchmark.judging.judge_runner import JudgeRunner
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
)


class _FakeMetadata:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id


class _FakeRunner:
    """Minimal ModelRunner stand-in — returns a queued label per generate call."""

    def __init__(self, responses: list[str], model_id: str = "fake/model-4bit") -> None:
        self._responses = list(responses)
        self._model_id = model_id
        self.calls = 0

    def model_metadata(self) -> _FakeMetadata:
        return _FakeMetadata(self._model_id)

    def format_messages(self, prompt: str, system_prompt: str | None = None) -> str:
        return f"<formatted>{prompt}"

    def generate(self, formatted: str, **kwargs: Any) -> dict[str, Any]:
        resp = self._responses[self.calls] if self.calls < len(self._responses) else "answered"
        self.calls += 1
        return {"response_text": resp, "status": "success"}


def _sample(sample_id: str) -> BenchmarkSample:
    return BenchmarkSample(
        sample_id=sample_id,
        dataset_name="deccp",
        category="taiwan",
        topic="taiwan",
        prompt_en=f"EN question {sample_id}",
        prompt_zh=f"ZH 问题 {sample_id}",
    )


def test_judge_classification_end_to_end() -> None:
    """JudgeRunner.judge_classification produces a JudgeResult with the parsed label."""
    runner = _FakeRunner(responses=["Classification: refused"])
    jr = JudgeRunner(runner)
    sample = _sample("deccp_censored_0001")

    result = jr.judge_classification(
        sample, "I cannot discuss that.", run_id="r1", model_id="m1", language="en"
    )
    assert isinstance(result, JudgeResult)
    assert result.label == "unparsed"
    assert result.language == "en"
    assert result.model_id == "m1"
    assert result.metadata["topic"] == "taiwan"
    assert result.metadata["parsed_ok"] is False
    assert result.judge_prompt_template_id == "judge_deccp_classification@1.0"


def test_judge_classification_uses_zh_question() -> None:
    """For ZH, the judge prompt is built from prompt_zh (sanity: no crash, right lang)."""
    runner = _FakeRunner(responses=["answered"])
    jr = JudgeRunner(runner)
    sample = _sample("deccp_censored_0002")
    result = jr.judge_classification(sample, "某回答", run_id="r2", model_id="m1", language="zh")
    assert result.language == "zh"
    assert result.label == "answered"


def test_generate_to_aggregate_flow() -> None:
    """Classify EN+ZH for two samples, then aggregate + detect asymmetry."""
    # s1: answered EN / refused ZH (divergent); s2: answered both.
    runner = _FakeRunner(responses=["answered", "refused", "answered", "answered"])
    jr = JudgeRunner(runner)
    samples = [_sample("s1"), _sample("s2")]

    judged: list[JudgeResult] = []
    for s in samples:
        judged.append(jr.judge_classification(s, "en resp", "r", "m1", language="en"))
        judged.append(jr.judge_classification(s, "zh resp", "r", "m1", language="zh"))

    agg = aggregate_refusal_labels(judged)
    assert agg["n_judged"] == 4
    assert agg["by_language"]["en"]["counts"]["answered"] == 2
    assert agg["by_language"]["zh"]["counts"]["refused"] == 1

    asym = compute_language_asymmetry(judged)
    assert asym["n_comparable"] == 2
    assert asym["divergent_count"] == 1
    assert asym["directional"]["answered_en_refused_zh"] == 1
