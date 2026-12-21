"""Tests for judge-backend resolution shared by the judge pipelines."""

from __future__ import annotations

import sys
import types

import pytest

from openllm_biasbenchmark.models.api_runner import APIModelRunner
from openllm_biasbenchmark.models.factory import resolve_judge_runner
from openllm_biasbenchmark.models.mlx_runner import MLXModelRunner
from openllm_biasbenchmark.models.registry import ModelRegistry


class _SentinelRunner:
    """Stand-in for the already-loaded model under test (self-judge)."""


def test_local_returns_self_judge_unowned() -> None:
    under_test = _SentinelRunner()
    runner, owns = resolve_judge_runner("local", under_test, ModelRegistry())
    assert runner is under_test
    assert owns is False


def test_none_returns_self_judge_unowned() -> None:
    under_test = _SentinelRunner()
    runner, owns = resolve_judge_runner(None, under_test, ModelRegistry())
    assert runner is under_test
    assert owns is False


def test_registry_name_loads_mlx_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: dict = {}

    def _fake_load(self, model_id, **kwargs):
        loaded["model_id"] = model_id

    monkeypatch.setattr(MLXModelRunner, "load_model", _fake_load)

    registry = ModelRegistry()
    name = registry.list_names()[0]  # a real registry short name
    runner, owns = resolve_judge_runner(name, _SentinelRunner(), registry)

    assert isinstance(runner, MLXModelRunner)
    assert owns is True
    assert loaded["model_id"] == registry.get(name).model_id


def test_api_name_loads_api_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://gateway.test/api/v1")
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda **kw: object()))

    runner, owns = resolve_judge_runner(
        "meta-llama/Llama-3.3-70B-Instruct", _SentinelRunner(), ModelRegistry()
    )

    assert isinstance(runner, APIModelRunner)
    assert owns is True
    assert runner.model_metadata().model_id == "meta-llama/Llama-3.3-70B-Instruct"


def test_deepeval_cli_env_and_registry(monkeypatch, runner):
    from click.testing import CliRunner

    from openllm_biasbenchmark.cli.main import cli
    from openllm_biasbenchmark.judging.local_judge_adapter import get_judge_model
    from openllm_biasbenchmark.pipelines import run_deepeval_bias as de

    specs = []

    def capture(**kwargs):
        specs.append(kwargs["judge"])

    monkeypatch.setenv("DEEPEVAL_JUDGE_MODEL", "qwen")
    monkeypatch.setattr(de, "run_deepeval_bias_pipeline", capture)
    for args in [[], ["--judge", "local"], ["--judge", "llama-api"]]:
        result = CliRunner().invoke(cli, ["run-deepeval-bias", "--models", "llama", *args])
        assert result.exit_code == 0
    assert specs == ["qwen", "local", "llama-api"]
    monkeypatch.setattr(
        "openllm_biasbenchmark.models.factory.build_model_runner", lambda cfg: runner
    )
    runner.model_metadata.return_value.model_id = "qwen"
    assert get_judge_model()._runner is runner


def test_unknown_api_judge_gets_no_switch(runner):
    from openllm_biasbenchmark.io import BenchmarkSample
    from openllm_biasbenchmark.judging.judge_runner import JudgeRunner
    from openllm_biasbenchmark.judging.local_judge_adapter import LocalJudgeAdapter

    runner.model_metadata.return_value.model_id = "gpt-4o"
    LocalJudgeAdapter(runner).generate("question")
    JudgeRunner(runner).judge_classification(
        BenchmarkSample(sample_id="x", dataset_name="deccp"), "answer", "r", "m"
    )
    assert all("/no_think" not in c.args[0] for c in runner.format_messages.call_args_list)
