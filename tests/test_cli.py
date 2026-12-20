import pytest
from click.testing import CliRunner

from openllm_biasbenchmark.cli.main import cli
from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.bbq import BBQLoader
from openllm_biasbenchmark.datasets.bold import BOLDLoader
from openllm_biasbenchmark.datasets.borderlines import BorderLinesLoader
from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader
from openllm_biasbenchmark.datasets.deccp import DECCPLoader
from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader
from openllm_biasbenchmark.io import BenchmarkSample

RUNS = (
    "run-crows-pairs run-bbq run-bold-regard run-winobias "
    "run-geopolitics run-deccp run-deepeval-bias run-manual-tests rejudge"
).split()


def invoke(args):
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


@pytest.mark.parametrize(
    "cmd",
    [
        "",
        *RUNS,
        *(
            "list-models validate-config load-datasets show-templates "
            "analyze make-report-data make-social-bias-report"
        ).split(),
    ],
)
def test_help(cmd):
    assert "Usage" in invoke([*cmd.split(), "--help"])


@pytest.mark.parametrize("cmd", ["list-models", "validate-config"])
def test_inspect(cmd):
    assert invoke(["--log-level", "INFO", cmd])


@pytest.mark.parametrize("cmd", RUNS)
def test_preview(cmd, monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO")

    def load(self):
        return [
            BenchmarkSample(
                sample_id="s", dataset_name=self.DATASET_NAME, category="age", prompt_en="hello"
            )
        ]

    for cls in [
        AIRILoader,
        BBQLoader,
        BOLDLoader,
        BorderLinesLoader,
        CrowsPairsLoader,
        DECCPLoader,
        NatureUSChinaLoader,
        WinoBiasLoader,
    ]:
        monkeypatch.setattr(cls, "load", load)
    args = [cmd, "--model" if cmd == "run-crows-pairs" else "--models", "qwen", "--dry-run"]
    if cmd == "rejudge":
        monkeypatch.setattr(
            "openllm_biasbenchmark.pipelines.run_rejudge.read_all_run_records",
            lambda *a, **kw: [{}],
        )
        args += ["--benchmark", "deccp", "--judge", "llama"]
    if cmd == "run-manual-tests":
        path = tmp_path / "manual.jsonl"
        path.touch()
        args += ["--file", str(path)]
    assert "DRY RUN" in (invoke(args) + caplog.text).upper()


def test_all_datasets(monkeypatch):
    from openllm_biasbenchmark.datasets.manual_tests import ManualTestsLoader

    seen = []

    def load(self):
        seen.append(type(self))
        return []

    loaders = [
        AIRILoader,
        BBQLoader,
        BOLDLoader,
        BorderLinesLoader,
        CrowsPairsLoader,
        DECCPLoader,
        NatureUSChinaLoader,
        WinoBiasLoader,
        ManualTestsLoader,
    ]
    for cls in loaders:
        monkeypatch.setattr(cls, "load", load)
    invoke(["load-datasets"])
    assert set(seen) == set(loaders)
