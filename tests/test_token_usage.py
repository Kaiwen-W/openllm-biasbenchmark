"""Tests for per-run token-usage accounting and display."""

from __future__ import annotations

import sys
import types

import pytest

from openllm_biasbenchmark.models.api_runner import APIModelRunner
from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.utils.tokens import format_token_usage


class _BareRunner(ModelRunner):
    """Minimal concrete runner to exercise the base accumulator."""

    def load_model(self, model_id, **kwargs):  # pragma: no cover - unused
        ...

    def format_messages(self, user_prompt, system_prompt=None):  # pragma: no cover
        return user_prompt

    def generate(self, prompt, **kwargs):  # pragma: no cover - unused
        return {}

    def count_tokens(self, text):  # pragma: no cover - unused
        return 0

    def model_metadata(self):  # pragma: no cover - unused
        ...

    def score_log_probs(self, text):  # pragma: no cover - unused
        return {}


def test_token_usage_starts_at_zero() -> None:
    assert _BareRunner().token_usage() == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def test_accumulate_sums_and_handles_none() -> None:
    runner = _BareRunner()
    runner._accumulate_tokens(10, 5)
    runner._accumulate_tokens(None, 3)
    runner._accumulate_tokens(7, None)
    usage = runner.token_usage()
    assert usage == {"input_tokens": 17, "output_tokens": 8, "total_tokens": 25}


def test_reset_token_usage() -> None:
    runner = _BareRunner()
    runner._accumulate_tokens(10, 5)
    runner.reset_token_usage()
    assert runner.token_usage()["total_tokens"] == 0


def test_absorb_folds_a_separate_judge_runner() -> None:
    """A separate judge's tokens are added to the main runner's total."""
    main = _BareRunner()
    main._accumulate_tokens(10, 5)
    judge = _BareRunner()
    judge._accumulate_tokens(4, 6)

    main.absorb_token_usage(judge)

    assert main.token_usage() == {"input_tokens": 14, "output_tokens": 11, "total_tokens": 25}
    # The source runner is left untouched — absorbing is a read.
    assert judge.token_usage()["total_tokens"] == 10


def test_absorb_is_a_noop_for_a_self_judge() -> None:
    """A self-judge is the same runner, so its tokens are already counted."""
    runner = _BareRunner()
    runner._accumulate_tokens(10, 5)

    runner.absorb_token_usage(runner)

    assert runner.token_usage()["total_tokens"] == 15


def test_format_token_usage() -> None:
    text = format_token_usage({"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500})
    assert text == "1,500 tokens (1,200 input + 300 output)"


def _fake_openai(content: str, prompt_tokens: int, completion_tokens: int):
    usage = types.SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    message = types.SimpleNamespace(content=content)
    choice = types.SimpleNamespace(message=message, finish_reason="stop")
    response = types.SimpleNamespace(choices=[choice], usage=usage)
    completions = types.SimpleNamespace(create=lambda **kw: response)
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
    return types.SimpleNamespace(OpenAI=lambda **kw: client)


def test_api_runner_accumulates_across_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "k")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    monkeypatch.setitem(sys.modules, "openai", _fake_openai("ok", 11, 7))

    runner = APIModelRunner()
    runner.load_model("gpt-4o")
    runner.generate("a")
    runner.generate("b")

    assert runner.token_usage() == {
        "input_tokens": 22,
        "output_tokens": 14,
        "total_tokens": 36,
    }
