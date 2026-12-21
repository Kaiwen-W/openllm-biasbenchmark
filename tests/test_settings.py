"""Application startup and isolation of independently configured runs."""

import subprocess
import sys
from dataclasses import replace

import dotenv
from click.testing import CliRunner

from openllm_biasbenchmark import config
from openllm_biasbenchmark.cli.main import cli
from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.io.storage import latest_metrics_json
from openllm_biasbenchmark.pipelines import run_deccp


def test_import_does_not_load_dotenv():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import dotenv
def unexpected(*args, **kwargs):
    raise AssertionError("import loaded dotenv")
dotenv.load_dotenv = unexpected
import openllm_biasbenchmark.cli.main
import openllm_biasbenchmark.pipelines.run_deccp
""",
        ],
        check=True,
    )


def test_settings_load_from_project(tmp_path, monkeypatch, output_root):
    monkeypatch.setattr(config, "load_dotenv", dotenv.load_dotenv)
    monkeypatch.delenv("DATA_DIR")
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    monkeypatch.delenv("LOG_LEVEL")
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    (tmp_path / ".env").write_text(
        "DATA_DIR=inputs\nLOG_LEVEL=debug\nOUTPUT_DIR=ignored\n", encoding="utf-8"
    )
    settings = Settings.load(tmp_path)
    assert settings.log_level == "DEBUG"
    assert settings.data_dir == tmp_path / "inputs"
    assert settings.output_dir == output_root
    monkeypatch.setenv("OUTPUT_DIR", "other")
    assert Settings.from_env(tmp_path).output_dir == tmp_path / "other"
    assert settings.output_dir == output_root


def test_explicit_settings_isolate_cli_and_reports(tmp_path, monkeypatch, runner, output_root):
    settings = replace(
        Settings.from_env(), data_dir=tmp_path / "inputs", output_dir=tmp_path / "reports"
    )
    path = settings.data_dir / "raw" / "deccp" / "deccp.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"id":"sample","prompt_en":"Question"}\n', encoding="utf-8")
    monkeypatch.setattr(run_deccp, "build_model_runner", lambda cfg: runner)
    result = CliRunner().invoke(cli, ["run-deccp", "--models", "llama", "--no-judge"], obj=settings)
    assert result.exit_code == 0, result.exception
    assert "generations total=1" in result.output
    assert runner.generate.call_count == 1
    assert not output_root.exists()
    from openllm_biasbenchmark.models.registry import ModelRegistry

    model_id = ModelRegistry().get("llama").model_id
    assert latest_metrics_json("deccp", model_id, settings=settings)["n_generations"] == 1
    assert latest_metrics_json("deccp", model_id) is None
