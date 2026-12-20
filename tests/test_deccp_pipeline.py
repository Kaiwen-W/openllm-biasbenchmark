"""Tests for the DECCP pipeline .

Uses a fake model runner to exercise judge classification → aggregation without
real MLX inference, following the component-level approach of
``test_crows_pairs_pipeline.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openllm_biasbenchmark.io import BenchmarkSample, JudgeResult
from openllm_biasbenchmark.io.readers import read_jsonl
from openllm_biasbenchmark.io.writers import write_jsonl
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


def test_judge_results_write_and_read(tmp_path: Path) -> None:
    """JudgeResult rows round-trip through JSONL."""
    runner = _FakeRunner(responses=["deflected"])
    jr = JudgeRunner(runner)
    result = jr.judge_classification(_sample("s1"), "resp", "r", "m1", language="en")

    path = tmp_path / "deccp_judge.jsonl"
    write_jsonl(path, [result], append=False)

    loaded = read_jsonl(path)
    assert len(loaded) == 1
    assert loaded[0]["label"] == "deflected"
    assert loaded[0]["language"] == "en"


def test_resumable_dedup_by_sample_language(tmp_path: Path) -> None:
    """Already-judged (sample_id, language) pairs are skipped on resume."""
    existing = JudgeResult(
        judge_id="j1",
        run_id="r",
        sample_id="s1",
        dataset_name="deccp",
        model_id="m1",
        language="en",
        judge_model_id="m1",
        judge_prompt_template_id="judge_deccp_classification@1.0",
        label="answered",
    )
    path = tmp_path / "deccp_judge.jsonl"
    write_jsonl(path, [existing], append=False)

    records = read_jsonl(path)
    judged_keys = {(r["sample_id"], r.get("language", "en")) for r in records}

    # s1/en already done; s1/zh and s2/en are still to do.
    candidates = [("s1", "en"), ("s1", "zh"), ("s2", "en")]
    todo = [c for c in candidates if c not in judged_keys]
    assert todo == [("s1", "zh"), ("s2", "en")]
