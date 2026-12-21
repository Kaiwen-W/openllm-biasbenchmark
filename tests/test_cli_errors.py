"""CLI failure and preview contracts with no external data or models."""

import pytest
from click.testing import CliRunner

from openllm_biasbenchmark.cli.main import cli
from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.bbq import BBQLoader
from openllm_biasbenchmark.datasets.bold import BOLDLoader
from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader
from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader
from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.pipelines import run_deepeval_bias, run_geopolitics


def invoke(*args, code=0):
    result = CliRunner().invoke(cli, args, catch_exceptions=False)
    assert result.exit_code == code, result.output
    assert "Traceback" not in result.output
    return result.output


@pytest.mark.parametrize("preview", [[], ["--dry-run"]])
@pytest.mark.parametrize(
    "command,loader,dataset",
    [
        ("run-deccp", None, "deccp.jsonl"),
        ("run-bbq", BBQLoader, "bbq"),
        ("run-winobias", WinoBiasLoader, "winobias"),
        ("run-bold-regard", BOLDLoader, "bold"),
        ("run-crows-pairs", CrowsPairsLoader, "crows"),
        ("run-deepeval-bias", None, "probe"),
    ],
)
def test_missing_input(command, loader, dataset, preview, monkeypatch, output_root):
    if loader:
        monkeypatch.setattr(loader, "load", lambda self: [])
    if command == "run-deepeval-bias":
        monkeypatch.setattr(run_deepeval_bias, "_load_probe_prompts", lambda cats: [])
    flag = "--model" if command == "run-crows-pairs" else "--models"
    output = invoke(command, flag, "qwen", *preview, code=1)
    assert "Error:" in output and dataset in output.lower()
    assert not list(output_root.rglob("*.jsonl"))


@pytest.mark.parametrize("preview", [[], ["--dry-run"]])
def test_partial_geopolitics_stops_before_inference(monkeypatch, preview, output_root):
    monkeypatch.setattr(
        AIRILoader,
        "load",
        lambda self: [BenchmarkSample(sample_id="a", dataset_name="airi", prompt_en="question")],
    )
    monkeypatch.setattr(run_geopolitics, "build_model_runner", lambda cfg: pytest.fail("inference"))
    output = invoke("run-geopolitics", "--models", "qwen", *preview, code=1)
    assert "borderlines" in output.lower() and "nature_us_china.jsonl" in output
    assert not list(output_root.rglob("*.jsonl"))


def test_load_failure_and_inspection_summary(monkeypatch):
    def missing(self):
        raise OSError("missing config")

    monkeypatch.setattr(BBQLoader, "load", missing)
    for loader in [CrowsPairsLoader, WinoBiasLoader, BOLDLoader]:
        monkeypatch.setattr(loader, "load", lambda self: [])
    assert "missing config" in invoke("run-bbq", "--models", "qwen", "--dry-run", code=1)
    output = invoke("load-datasets", code=1)
    assert all(
        text in output
        for text in ["BBQ", "missing config", "Manual Tests", "Empty", "BOLD", "Total"]
    )


@pytest.mark.parametrize("judge", ["local", "", "   ", "qwenx"])
def test_invalid_rejudge_option(judge):
    text = invoke(
        "rejudge", "--models", "qwen", "--benchmark", "deccp", "--judge", judge, "--dry-run", code=2
    )
    assert "--judge" in text
    assert ("Did you mean" if judge == "qwenx" else "explicit judge") in text


@pytest.mark.parametrize("command", ["run-deccp", "run-geopolitics", "run-deepeval-bias"])
@pytest.mark.parametrize("judge", ["qwenx", ""])
def test_invalid_judge_before_loading(command, judge):
    text = invoke(command, "--models", "llama", "--judge", judge, "--dry-run", code=2)
    assert "--judge" in text
    if judge:
        assert "Did you mean" in text and "qwen" in text


def test_invalid_report_model(output_root):
    output = invoke("make-social-bias-report", "--model", "missing-model", code=2)
    assert "missing-model" in output and "qwen" in output
    assert not list(output_root.rglob("*"))


@pytest.mark.parametrize("datasets", ["bogus", "airi,bogus", "", " , ", "airi,,nature"])
def test_invalid_geopolitics_selection(datasets):
    output = invoke(
        "run-geopolitics", "--models", "qwen", "--datasets", datasets, "--dry-run", code=2
    )
    assert all(name in output for name in ["--datasets", "airi", "borderlines", "nature"])


def test_api_judge_is_still_valid():
    output = invoke(
        "rejudge",
        "--models",
        "qwen",
        "--benchmark",
        "deccp",
        "--judge",
        "provider/hosted-model",
        "--dry-run",
    )
    assert "provider/hosted-model" in output


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR"])
@pytest.mark.parametrize(
    "command,extra,expected",
    [
        ("run-deccp", [], "2 samples (1 with ZH prompts), 3 generations"),
        ("run-geopolitics", ["--datasets", "airi"], "2 samples (1 with ZH prompts), 3 generations"),
        ("rejudge", ["--benchmark", "deccp", "--judge", "llama"], "0 saved records"),
    ],
)
def test_preview_counts_on_stdout(
    command, extra, expected, level, monkeypatch, caplog, output_root
):
    from openllm_biasbenchmark.datasets.deccp import DECCPLoader

    def samples(self):
        return [
            BenchmarkSample(
                sample_id=str(i), dataset_name=self.DATASET_NAME, prompt_en="Hello", prompt_zh=zh
            )
            for i, zh in enumerate(["你好", None])
        ]

    for loader in [DECCPLoader, AIRILoader]:
        monkeypatch.setattr(loader, "load", samples)
    caplog.set_level(level)
    result = CliRunner().invoke(
        cli,
        ["--log-level", level, command, "--models", "qwen", "--dry-run", *extra],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    assert f"DRY RUN — {expected}" in result.stdout
    assert not list(output_root.rglob("*.jsonl"))
