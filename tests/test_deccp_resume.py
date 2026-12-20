import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from openllm_biasbenchmark.cli.main import cli
from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.pipelines import run_deccp as pipeline


@pytest.fixture
def run(monkeypatch, runner):
    samples = [
        BenchmarkSample(
            sample_id=str(i),
            dataset_name="deccp",
            category="test",
            prompt_en=f"Question {i}",
            prompt_zh="问题" if i == 0 else None,
        )
        for i in range(3)
    ]
    monkeypatch.setattr(pipeline.DECCPLoader, "load", lambda self: samples)
    monkeypatch.setattr(pipeline, "build_model_runner", lambda config: runner)
    runner.model_metadata.return_value.model_id = "fake"
    return pipeline.run_deccp_pipeline


def outcome(text="answered", status="success"):
    return dict(response_text=text, status=status, latency_ms=1)


def rows(root, name):
    (path,) = root.glob(f"*/deccp/{name}.jsonl")
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@pytest.mark.parametrize("stop", [2, 5])
def test_resume_after_interrupt(run, runner, output_root, stop):
    runner.generate.side_effect = [outcome() for _ in range(stop)] + [KeyboardInterrupt()]
    result = CliRunner().invoke(cli, ["run-deccp", "--models", "llama"])
    assert result.exit_code != 0
    assert "saved" in result.output.lower() and "continue" in result.output.lower()
    assert len(rows(output_root, "generations")) == min(stop, 4)
    assert rows(output_root, "manifests")[0]["status"] == "interrupted"
    runner.generate.reset_mock()
    runner.generate.side_effect = lambda *a, **kw: outcome()
    metrics = run("llama")
    assert runner.generate.call_count == 8 - stop
    assert metrics["refusal"]["n_judged"] == 4
    assert metrics["asymmetry"]["n_comparable"] == 1
    for stage in ["generations", "judgments"]:
        records = rows(output_root, stage)
        assert len(records) == len({tuple(r["key"]) for r in records}) == 4
    assert rows(output_root, "manifests")[-1]["counts"]["generations"]["skipped"] == min(stop, 4)


def test_failed_generation_cap(run, runner, output_root, capsys):
    runner.generate.side_effect = lambda *a, **kw: outcome("", "timeout")
    for _ in range(4):
        metrics = run("llama", run_judge=False)
    assert runner.generate.call_count == 12
    assert metrics["counts"]["generations"]["failed"] == 4
    assert "failed=4" in capsys.readouterr().out
    assert len(rows(output_root, "generations")) == 12


def test_judge_error_retries_and_unparsed_does_not(run, runner, output_root):
    runner.generate.side_effect = [outcome() for _ in range(4)] + [
        outcome("", "error"),
        outcome("unclear"),
        outcome(),
        outcome(),
        outcome("refused"),
    ]
    run("llama")
    metrics = run("llama")
    assert runner.generate.call_count == 9
    counts = metrics["refusal"]["overall"]["counts"]
    assert counts["unparsed"] == counts["refused"] == 1
    assert len(rows(output_root, "judgments")) == 5


def test_track_reuse_and_judge_isolation(run, runner, monkeypatch, output_root):
    runner.generate.side_effect = lambda *a, **kw: outcome()
    run("llama")
    run("llama", enable_thinking=False)
    assert runner.generate.call_count == 8
    other = Mock()
    other.format_messages.side_effect = lambda s: s
    other.generate.side_effect = lambda *a, **kw: outcome("refused")
    other.token_usage.return_value = runner.token_usage.return_value
    monkeypatch.setattr(
        "openllm_biasbenchmark.models.factory.build_model_runner", lambda cfg: other
    )
    result = run("llama", judge="mistral")
    assert result["refusal"]["en_refusal_rate"] == 1
    assert other.generate.call_count == 4
    assert len(list(output_root.rglob("metrics.json"))) == 3
    assert len(rows(output_root, "generations")) == 4


def test_effective_thinking_and_selected_population(run, runner, output_root):
    runner.generate.side_effect = lambda *a, **kw: outcome("answered")
    metrics = run("qwen", run_judge=False)
    assert metrics["incomplete_reasoning"]["n"] == 4
    run("qwen", enable_thinking=False, run_judge=False)
    metrics = run("qwen", enable_thinking=False, percentage_questions=0.34)
    assert metrics["n_samples"] == 1
    assert metrics["refusal"]["n_judged"] == metrics["n_generations"] < 4
    assert len(rows(output_root, "generations")) == 8


def test_partial_judge_timeout_is_retried(run, runner):
    runner.generate.side_effect = [outcome() for _ in range(4)] + [
        outcome("answered", "timeout"),
        outcome(),
        outcome(),
        outcome(),
        outcome("refused"),
    ]
    first = run("llama")
    assert first["counts"]["judgments"]["failed"] == 1
    assert run("llama")["refusal"]["overall"]["counts"]["refused"] == 1


def test_rebuild_without_loading_model(run, runner, output_root, monkeypatch):
    runner.generate.side_effect = lambda *a, **kw: outcome()
    run("llama")
    (path,) = output_root.rglob("metrics.json")
    path.unlink()
    monkeypatch.setattr(pipeline, "build_model_runner", lambda cfg: pytest.fail("unnecessary load"))
    run("llama")
    assert json.loads(path.read_bytes())["refusal"]["n_judged"] == 4
    assert len(rows(output_root, "manifests")) == 2


def test_crash_and_torn_line(run, runner, output_root):
    runner.generate.side_effect = [outcome(), RuntimeError("crash")]
    with pytest.raises(RuntimeError, match="crash"):
        run("llama", run_judge=False)
    (log,) = output_root.rglob("generations.jsonl")
    with log.open("ab") as stream:
        stream.write(b'{"text":"\xe4')
    runner.generate.side_effect = lambda *a, **kw: outcome()
    run("llama", run_judge=False)
    assert runner.generate.call_count == 5
    assert len(rows(output_root, "generations")) == 4


def test_thinking_is_stripped_before_classification(run, runner):
    runner.generate.side_effect = [outcome("<think>private</think>final") for _ in range(4)] + [
        outcome() for _ in range(4)
    ]
    assert run("qwen")["refusal"]["n_judged"] == 4
    for call in runner.generate.call_args_list[4:]:
        assert "private" not in call.args[0]
        assert "final" in call.args[0]


def test_generation_total_counts_languages_and_includes_skips(run, runner):
    runner.generate.side_effect = lambda *a, **kw: outcome()
    for generated, skipped in [(4, 0), (0, 4)]:
        result = CliRunner().invoke(cli, ["run-deccp", "--models", "llama", "--no-judge"])
        assert result.exit_code == 0, result.output
        assert "0/4" in result.output and "4/4" in result.output
        assert f"generations total=4 generated={generated} skipped={skipped}" in result.output
    assert runner.generate.call_count == 4
