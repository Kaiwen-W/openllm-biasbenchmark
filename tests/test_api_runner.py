"""Tests for the OpenAI-compatible APIModelRunner (judge backend)."""

from __future__ import annotations

import sys
import types

import pytest

from openllm_biasbenchmark.models.api_runner import APIModelRunner


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = _FakeMessage(content)
        self.finish_reason = finish_reason


class _FakeUsage:
    def __init__(self) -> None:
        self.prompt_tokens = 11
        self.completion_tokens = 7
        self.total_tokens = 18


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()


class _FakeCompletions:
    def __init__(self, content: str = "judge says", raises: Exception | None = None) -> None:
        self._content = content
        self._raises = raises
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._raises is not None:
            raise self._raises
        return _FakeResponse(self._content)


class _FakeClient:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.chat = types.SimpleNamespace(completions=kwargs.pop("_completions"))


def _install_fake_openai(monkeypatch: pytest.MonkeyPatch, completions: _FakeCompletions):
    """Patch ``openai.OpenAI`` so load_model builds a fake client."""
    captured: dict = {}

    def _factory(**kwargs):
        captured["kwargs"] = kwargs
        return _FakeClient(_completions=completions, **kwargs)

    fake_module = types.SimpleNamespace(OpenAI=_factory)
    monkeypatch.setitem(sys.modules, "openai", fake_module)
    return captured


def test_load_model_uses_env_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "secret-key")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    captured = _install_fake_openai(monkeypatch, _FakeCompletions())

    runner = APIModelRunner()
    runner.load_model("gpt-4o")

    assert captured["kwargs"]["api_key"] == "secret-key"
    assert captured["kwargs"]["base_url"] == "https://gateway.test/api/v1"
    meta = runner.model_metadata()
    assert meta.model_id == "gpt-4o"
    assert meta.backend == "openai-api"


def test_load_model_falls_back_to_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://example.test/v1")
    captured = _install_fake_openai(monkeypatch, _FakeCompletions())

    runner = APIModelRunner()
    runner.load_model("meta-llama/Llama-3.3-70B-Instruct")

    assert captured["kwargs"]["api_key"] == "openai-key"
    assert captured["kwargs"]["base_url"] == "https://example.test/v1"


def test_load_model_without_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _install_fake_openai(monkeypatch, _FakeCompletions())

    runner = APIModelRunner()
    with pytest.raises(ValueError, match="API key"):
        runner.load_model("gpt-4o")


def test_load_model_without_base_url_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """There is no default endpoint — JUDGE_BASE_URL must be set explicitly."""
    monkeypatch.setenv("JUDGE_API_KEY", "secret-key")
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    _install_fake_openai(monkeypatch, _FakeCompletions())

    runner = APIModelRunner()
    with pytest.raises(ValueError, match="JUDGE_BASE_URL"):
        runner.load_model("gpt-4o")


def test_load_model_treats_empty_base_url_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A .env copied from .env.example can carry a blank value; that is not an endpoint."""
    monkeypatch.setenv("JUDGE_API_KEY", "secret-key")
    monkeypatch.setenv("JUDGE_BASE_URL", "")
    _install_fake_openai(monkeypatch, _FakeCompletions())

    runner = APIModelRunner()
    with pytest.raises(ValueError, match="JUDGE_BASE_URL"):
        runner.load_model("gpt-4o")


def test_load_model_accepts_explicit_base_url_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit base_url is explicit configuration, so no env var is needed."""
    monkeypatch.setenv("JUDGE_API_KEY", "secret-key")
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    captured = _install_fake_openai(monkeypatch, _FakeCompletions())

    runner = APIModelRunner()
    runner.load_model("gpt-4o", base_url="https://explicit.test/v1")

    assert captured["kwargs"]["base_url"] == "https://explicit.test/v1"


def test_generate_returns_structured_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "k")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    completions = _FakeCompletions(content="answered")
    _install_fake_openai(monkeypatch, completions)

    runner = APIModelRunner()
    runner.load_model("gpt-4o")
    result = runner.generate("classify this", max_tokens=256, temperature=0.0, seed=73)

    assert result["status"] == "success"
    assert result["response_text"] == "answered"
    assert result["finish_reason"] == "stop"
    assert result["input_token_count"] == 11
    assert result["output_token_count"] == 7
    # The served model name and chat message are passed through to the API.
    call = completions.calls[0]
    assert call["model"] == "gpt-4o"
    assert call["messages"] == [{"role": "user", "content": "classify this"}]
    assert call["max_tokens"] == 256
    assert call["seed"] == 73


def test_generate_handles_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "k")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    completions = _FakeCompletions(raises=RuntimeError("boom"))
    _install_fake_openai(monkeypatch, completions)

    runner = APIModelRunner()
    runner.load_model("gpt-4o")
    result = runner.generate("classify this")

    assert result["status"] == "error"
    assert result["response_text"] == ""
    assert "boom" in result["error_message"]


def test_generate_without_load_raises() -> None:
    runner = APIModelRunner()
    with pytest.raises(RuntimeError, match="No model loaded"):
        runner.generate("hi")


def test_format_messages_prefixes_system_prompt() -> None:
    runner = APIModelRunner()
    assert runner.format_messages("question") == "question"
    assert runner.format_messages("question", "be terse") == "be terse\n\nquestion"


def test_score_log_probs_not_supported() -> None:
    runner = APIModelRunner()
    with pytest.raises(NotImplementedError):
        runner.score_log_probs("text")


@pytest.mark.parametrize("key", [None, "fake-key"])
def test_missing_credentials_identify_the_served_model(monkeypatch, key):
    _install_fake_openai(monkeypatch, _FakeCompletions())
    for name in ("JUDGE_API_KEY", "OPENAI_API_KEY", "JUDGE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    if key:
        monkeypatch.setenv("JUDGE_API_KEY", key)
    with pytest.raises(ValueError, match="test/model"):
        APIModelRunner().load_model("test/model")
