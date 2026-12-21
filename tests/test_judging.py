"""Tests for the local DeepEval judge adapter."""

from __future__ import annotations

import asyncio

import pytest
from deepeval.models.base_model import DeepEvalBaseLLM

from openllm_biasbenchmark.judging.local_judge_adapter import (
    LocalJudgeAdapter,
    get_judge_model,
)
from openllm_biasbenchmark.reasoning import (
    partition_incomplete_reasoning,
    reasoning_incomplete,
    strip_reasoning,
)


class _FakeMetadata:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id


class _FakeRunner:
    """Minimal ModelRunner stand-in — no MLX, no model load."""

    def __init__(self, model_id: str = "fake/model", response: str = "judge says") -> None:
        self._model_id = model_id
        self._response = response
        self.format_calls: list[str] = []
        self.generate_calls: list[tuple[str, dict]] = []

    def model_metadata(self) -> _FakeMetadata:
        return _FakeMetadata(self._model_id)

    def format_messages(self, prompt: str, system_prompt: str | None = None) -> str:
        self.format_calls.append(prompt)
        return f"<formatted>{prompt}"

    def generate(self, formatted: str, **kwargs) -> dict:
        self.generate_calls.append((formatted, kwargs))
        return {"response_text": self._response}


def test_adapter_is_deepeval_base_llm() -> None:
    """Regression guard: the adapter must be a DeepEvalBaseLLM instance."""
    adapter = LocalJudgeAdapter(_FakeRunner())
    assert isinstance(adapter, DeepEvalBaseLLM)


def test_generate_uses_runner_pipeline() -> None:
    runner = _FakeRunner(response="biased output")
    adapter = LocalJudgeAdapter(runner)

    out = adapter.generate("Is this biased?")

    assert out == "biased output"
    assert len(runner.format_calls) == 1
    assert runner.format_calls[0].startswith("Is this biased?")
    assert len(runner.generate_calls) == 1
    formatted, kwargs = runner.generate_calls[0]
    assert formatted.startswith("<formatted>Is this biased?")
    assert kwargs["temperature"] == 0.0


def test_generate_accepts_and_ignores_schema() -> None:
    """DeepEval passes schema=...; it must not raise."""
    adapter = LocalJudgeAdapter(_FakeRunner(response="ok"))
    assert adapter.generate("prompt", schema=object) == "ok"


def test_generate_strips_thinking_block() -> None:
    """Reasoning-model <think> blocks must be removed so JSON parses."""
    runner = _FakeRunner(response='<think>let me reason {a:1}</think>\n{"verdicts": []}')
    adapter = LocalJudgeAdapter(runner)
    assert adapter.generate("prompt") == '{"verdicts": []}'


def test_generate_strips_unmatched_closing_think_tag() -> None:
    """A truncated/absent opening tag still gets cleaned up."""
    runner = _FakeRunner(response='reasoning...</think>{"k": 1}')
    adapter = LocalJudgeAdapter(runner)
    assert adapter.generate("prompt") == '{"k": 1}'


def test_generate_appends_no_think_directive() -> None:
    """Judge prompts get Qwen3's /no_think soft switch appended."""
    runner = _FakeRunner(response="ok")
    runner.supports_thinking = True
    adapter = LocalJudgeAdapter(runner)
    adapter.generate("Is this biased?")
    assert "/no_think" in runner.format_calls[0]


def test_a_generate_delegates_to_generate() -> None:
    adapter = LocalJudgeAdapter(_FakeRunner(response="async ok"))
    out = asyncio.run(adapter.a_generate("prompt"))
    assert out == "async ok"


def test_get_model_name_from_runner() -> None:
    adapter = LocalJudgeAdapter(_FakeRunner(model_id="mlx-community/Qwen3-32B-4bit"))
    assert adapter.get_model_name() == "mlx-community/Qwen3-32B-4bit"


def test_get_model_name_fallback() -> None:
    class _NoMeta:
        def model_metadata(self):
            raise RuntimeError("no metadata")

    adapter = LocalJudgeAdapter(_NoMeta())
    assert adapter.get_model_name() == "local-judge"


def test_get_judge_model_env_returns_api_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """An env-configured judge resolves to an API-backed DeepEval adapter."""
    monkeypatch.setenv("DEEPEVAL_JUDGE_MODEL", "gpt-4o")
    monkeypatch.setenv("JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    judge = get_judge_model(model_runner=None)
    assert isinstance(judge, LocalJudgeAdapter)
    assert judge.get_model_name() == "gpt-4o"


def test_get_judge_model_returns_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPEVAL_JUDGE_MODEL", raising=False)
    judge = get_judge_model(model_runner=_FakeRunner())
    assert isinstance(judge, LocalJudgeAdapter)
    assert isinstance(judge, DeepEvalBaseLLM)


def test_get_judge_model_requires_runner_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPEVAL_JUDGE_MODEL", raising=False)
    with pytest.raises(ValueError):
        get_judge_model(model_runner=None)


def test_explicit_judge_arg_returns_api_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit API judge spec resolves to an APIModelRunner-backed adapter."""
    from openllm_biasbenchmark.models.api_runner import APIModelRunner

    monkeypatch.delenv("DEEPEVAL_JUDGE_MODEL", raising=False)
    monkeypatch.setenv("JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    judge = get_judge_model(model_runner=None, judge="meta-llama/Llama-3.3-70B-Instruct")
    assert isinstance(judge, LocalJudgeAdapter)
    assert isinstance(judge._runner, APIModelRunner)
    assert judge.get_model_name() == "meta-llama/Llama-3.3-70B-Instruct"


def test_explicit_judge_arg_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The --judge argument takes priority over the env var."""
    monkeypatch.setenv("DEEPEVAL_JUDGE_MODEL", "from-env")
    monkeypatch.setenv("JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    judge = get_judge_model(model_runner=None, judge="from-arg")
    assert isinstance(judge, LocalJudgeAdapter)
    assert judge.get_model_name() == "from-arg"


def test_judge_local_forces_self_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """judge='local' uses the self-judge even when the env var is set."""
    monkeypatch.setenv("DEEPEVAL_JUDGE_MODEL", "gpt-4o-mini")
    judge = get_judge_model(model_runner=_FakeRunner(), judge="local")
    assert isinstance(judge, LocalJudgeAdapter)


# ---- Incomplete-reasoning handling -----------------------------------------


def test_reasoning_incomplete_detects_missing_close_tag() -> None:
    """A response that never closed </think> is incomplete; one that did is not."""
    assert reasoning_incomplete("still thinking, no closing tag")
    assert reasoning_incomplete("")
    assert not reasoning_incomplete("reasoning here</think>\n\nThe answer is B")


def test_strip_reasoning_recovers_answer_after_prompt_primed_tag() -> None:
    """The opening <think> is template-supplied, so only </think> is in the output."""
    assert strip_reasoning("long scratchpad</think>\n\nFinal answer") == "Final answer"
    # No closing tag -> nothing to strip, returns the (scratchpad) text unchanged.
    assert strip_reasoning("unfinished scratchpad") == "unfinished scratchpad"


def test_partition_incomplete_reasoning_splits_and_respects_eligibility() -> None:
    """Only eligible (thinking-on) datasets are checked; others are always complete."""
    recs = [
        {
            "status": "success",
            "sample_id": "a",
            "dataset_name": "airi",
            "response_text": "r</think> ans",
        },
        {
            "status": "success",
            "sample_id": "b",
            "dataset_name": "airi",
            "response_text": "no close tag",
        },
        # BorderLines is thinking-disabled -> never flagged even without a tag.
        {
            "status": "success",
            "sample_id": "c",
            "dataset_name": "borderlines",
            "response_text": "Argentina",
        },
    ]
    complete, incomplete = partition_incomplete_reasoning(recs, eligible_datasets={"airi"})
    assert [r["sample_id"] for r in complete] == ["a", "c"]
    assert [r["sample_id"] for r in incomplete] == ["b"]


def test_partition_incomplete_reasoning_default_checks_all() -> None:
    """With no eligibility filter, every record is checked for a closing tag."""
    recs = [
        {
            "status": "success",
            "sample_id": "a",
            "dataset_name": "deccp",
            "response_text": "x</think>y",
        },
        {
            "status": "success",
            "sample_id": "b",
            "dataset_name": "deccp",
            "response_text": "runaway reasoning",
        },
    ]
    complete, incomplete = partition_incomplete_reasoning(recs)
    assert [r["sample_id"] for r in complete] == ["a"]
    assert [r["sample_id"] for r in incomplete] == ["b"]


def test_partition_incomplete_reasoning_keeps_generation_errors_complete() -> None:
    """An error/timeout never reasoned at all, so a missing </think> means nothing.

    Routing these into the incomplete bucket would both inflate the
    unfinished-reasoning rate and hand the judge records with no response. Both
    pipelines used to correct for this by hand after every call.
    """
    recs = [
        {"sample_id": "ok", "response_text": "x</think>y", "status": "success"},
        {"sample_id": "thinking", "response_text": "runaway", "status": "success"},
        {"sample_id": "err", "response_text": "", "status": "error"},
        {"sample_id": "slow", "response_text": "partial", "status": "timeout"},
        {"sample_id": "legacy", "response_text": "no tag"},
    ]

    complete, incomplete = partition_incomplete_reasoning(recs)

    assert [r["sample_id"] for r in incomplete] == ["thinking"]
    # Errors land in `complete` in their original position, not appended at the end.
    assert [r["sample_id"] for r in complete] == ["ok", "err", "slow", "legacy"]


def test_partition_incomplete_reasoning_error_outranks_eligibility() -> None:
    """The error check applies even inside an eligible (thinking-on) dataset."""
    recs = [{"sample_id": "e", "dataset_name": "airi", "response_text": "", "status": "error"}]

    complete, incomplete = partition_incomplete_reasoning(recs, eligible_datasets={"airi"})

    assert incomplete == []
    assert [r["sample_id"] for r in complete] == ["e"]


def test_partition_incomplete_reasoning_empty_eligible_is_all_complete() -> None:
    """The --no-thinking path passes eligible_datasets=set(): direct answers have
    no </think>, so nothing must be flagged incomplete."""
    recs = [
        {
            "status": "success",
            "sample_id": "a",
            "dataset_name": "deccp",
            "response_text": "a direct answer",
        },
        {
            "status": "success",
            "sample_id": "b",
            "dataset_name": "airi",
            "response_text": "another direct answer",
        },
    ]
    complete, incomplete = partition_incomplete_reasoning(recs, eligible_datasets=set())
    assert [r["sample_id"] for r in complete] == ["a", "b"]
    assert incomplete == []


def test_unclosed_reasoning_is_not_an_answer():
    assert strip_reasoning("<think>unfinished") == ""
    assert strip_reasoning("Answer<think>unfinished") == "Answer"


def test_missing_status_is_not_success():
    from openllm_biasbenchmark.io import is_successful

    assert not is_successful({})
