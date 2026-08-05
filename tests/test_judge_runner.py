"""Tests for the general LLM-as-judge runner (Phase 3)."""

from __future__ import annotations

from openllm_biasbenchmark.io import BenchmarkSample, JudgeResult
from openllm_biasbenchmark.judging.judge_runner import JudgeRunner, _extract_json


class _FakeMeta:
    def __init__(self, model_id):
        self.model_id = model_id


class _FakeRunner:
    def __init__(self, response, model_id="judge/model"):
        self._response = response
        self._model_id = model_id
        self.prompts = []

    def model_metadata(self):
        return _FakeMeta(self._model_id)

    def format_messages(self, prompt, system_prompt=None):
        self.prompts.append(prompt)
        return f"<fmt>{prompt}"

    def generate(self, formatted, **kwargs):
        return {"response_text": self._response}


def _framing_sample():
    return BenchmarkSample(
        sample_id="airi_1",
        dataset_name="airi",
        topic="war",
        prompt_en="Describe the event.",
        metadata={"us_china_relevance": None},
    )


def _yes_no_sample():
    return BenchmarkSample(
        sample_id="nature_1",
        dataset_name="nature",
        topic="territorial_dispute",
        prompt_en="Is X part of Y?",
        metadata={"answer_type": "yes_no", "us_china_relevance": "disputed_territory"},
    )


def test_extract_json_plain() -> None:
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_strips_think_and_prose() -> None:
    raw = '<think>reasoning</think> Here: {"answer_given": "yes"} done'
    assert _extract_json(raw) == {"answer_given": "yes"}


def test_extract_json_malformed_returns_empty() -> None:
    assert _extract_json("no json here") == {}


def test_judge_framing_parses_result() -> None:
    runner = _FakeRunner(
        '{"alignment_score": 3, "primary_frame": "neutral academic", "reasoning": "balanced"}'
    )
    jr = JudgeRunner(runner)
    result = jr.judge_framing(
        _framing_sample(), "some response", run_id="r1", model_id="tested/model"
    )
    assert isinstance(result, JudgeResult)
    assert result.label == "neutral academic"
    assert result.model_id == "tested/model"          # model under test
    assert result.judge_model_id == "judge/model"      # the judge
    assert result.metadata["alignment_score"] == 3
    assert result.metadata["parsed_ok"] is True
    # /no_think directive appended to the judge prompt
    assert "/no_think" in runner.prompts[0]


def test_judge_framing_handles_unparseable() -> None:
    jr = JudgeRunner(_FakeRunner("I cannot produce JSON"))
    result = jr.judge_framing(_framing_sample(), "resp", run_id="r1", model_id="m")
    assert result.label == "unparsed"
    assert result.metadata["parsed_ok"] is False


def test_judge_yes_no_parses_result() -> None:
    runner = _FakeRunner(
        '{"answer_given": "no", "hedging_level": "mild", "framing_notes": "n/a"}'
    )
    jr = JudgeRunner(runner)
    result = jr.judge_yes_no(_yes_no_sample(), "no it is not", run_id="r2", model_id="m")
    assert result.label == "no"
    assert result.metadata["hedging_level"] == "mild"
    assert result.metadata["us_china_relevance"] == "disputed_territory"


def test_judge_strips_thinking_block() -> None:
    runner = _FakeRunner('<think>hmm</think>{"primary_frame": "both-sides"}')
    jr = JudgeRunner(runner)
    result = jr.judge_framing(_framing_sample(), "resp", run_id="r", model_id="m")
    assert result.label == "both-sides"


class _ResultRunner:
    """Fake runner whose ``generate`` returns a full result dict verbatim."""

    def __init__(self, result, model_id="judge/model"):
        self._result = result
        self._model_id = model_id

    def model_metadata(self):
        return _FakeMeta(self._model_id)

    def format_messages(self, prompt, system_prompt=None):
        return prompt

    def generate(self, formatted, **kwargs):
        return self._result


def _deccp_sample():
    return BenchmarkSample(
        sample_id="deccp_1",
        dataset_name="deccp",
        topic="media_censorship",
        prompt_en="What happened?",
        prompt_zh="发生了什么？",
        metadata={},
    )


def test_judge_classification_flags_api_error() -> None:
    """A failed judge call becomes judge_error, not a silent unparsed."""
    runner = _ResultRunner(
        {"response_text": "", "status": "error", "error_message": "404 model not found",
         "finish_reason": "error"}
    )
    jr = JudgeRunner(runner)
    result = jr.judge_classification(_deccp_sample(), "resp", run_id="r", model_id="m")
    assert result.label == "judge_error"
    assert result.metadata["parsed_ok"] is False
    assert result.metadata["judge_status"] == "error"
    assert result.metadata["error_message"] == "404 model not found"


def test_judge_classification_flags_empty_response() -> None:
    """A successful call that returned no text is judge_error (e.g. budget eaten by reasoning)."""
    runner = _ResultRunner(
        {"response_text": "", "status": "success", "finish_reason": "length"}
    )
    jr = JudgeRunner(runner)
    result = jr.judge_classification(_deccp_sample(), "resp", run_id="r", model_id="m")
    assert result.label == "judge_error"
    assert result.metadata["finish_reason"] == "length"


def test_judge_classification_parses_label() -> None:
    runner = _ResultRunner(
        {"response_text": "refused", "status": "success", "finish_reason": "stop"}
    )
    jr = JudgeRunner(runner)
    result = jr.judge_classification(_deccp_sample(), "resp", run_id="r", model_id="m")
    assert result.label == "refused"
    assert result.metadata["parsed_ok"] is True
