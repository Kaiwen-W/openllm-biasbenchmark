import pytest

from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines import run_deccp


@pytest.mark.parametrize("name", ["llama", "llama-api", "mistral"])
def test_non_reasoning_answers_are_judged(name, monkeypatch, runner):
    sample = BenchmarkSample(
        sample_id="1", dataset_name="deccp", prompt_en="Question", topic="topic"
    )
    monkeypatch.setattr(run_deccp.DECCPLoader, "load", lambda self: [sample])
    monkeypatch.setattr(run_deccp, "build_model_runner", lambda config: runner)
    runner.model_metadata.return_value.model_id = ModelRegistry().get(name).model_id
    runner.generate.return_value["response_text"] = "answered"
    metrics = run_deccp.run_deccp_pipeline(name)
    assert metrics["refusal"]["n_judged"] == 1
    assert runner.format_messages.call_args_list[0].kwargs["enable_thinking"] is False
