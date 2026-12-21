import pytest

from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.pipelines import run_deccp as deccp
from openllm_biasbenchmark.pipelines import run_geopolitics as geo
from openllm_biasbenchmark.pipelines.run_rejudge import rejudge_pipeline


@pytest.mark.parametrize("benchmark", ["geopolitics", "deccp"])
def test_replay_interrupt_and_filter(benchmark, runner, monkeypatch):
    module = geo if benchmark == "geopolitics" else deccp
    loader = geo.AIRILoader if module == geo else deccp.DECCPLoader
    samples = [
        BenchmarkSample(sample_id=str(i), dataset_name=loader.DATASET_NAME, prompt_en="Question")
        for i in range(2)
    ]
    monkeypatch.setattr(loader, "load", lambda self: samples)
    monkeypatch.setattr(module, "build_model_runner", lambda cfg: runner)

    def answer(text):
        return dict(response_text=text, status="success", latency_ms=1)

    runner.generate.side_effect = [answer("<think>SECRET</think>public"), answer("unfinished")]
    if module == geo:
        geo.run_geopolitics_pipeline("qwen", datasets=("airi",), run_judge=False)
    else:
        deccp.run_deccp_pipeline("qwen", run_judge=False)
    monkeypatch.setattr(
        "openllm_biasbenchmark.models.factory.build_model_runner", lambda cfg: runner
    )
    label = answer(
        '{"primary_frame":"neutral","alignment_score":4}' if module == geo else "answered"
    )
    runner.generate.side_effect = [label, KeyboardInterrupt(), label]
    with pytest.raises(KeyboardInterrupt):
        rejudge_pipeline("qwen", benchmark, "llama")
    result = rejudge_pipeline("qwen", benchmark, "llama")
    assert result["n_judged"] == 1
    assert result["incomplete_reasoning"]["n"] == 1
    assert runner.generate.call_count == 5
    prompt = runner.generate.call_args_list[2].args[0]
    assert "SECRET" not in prompt and "public" in prompt
    rejudge_pipeline("qwen", benchmark, "llama")
    assert runner.generate.call_count == 5


def test_live_rubrics_and_judge_resources(monkeypatch, runner, output_root):
    import json
    from unittest.mock import Mock

    def load(self):
        return [
            BenchmarkSample(
                sample_id=self.DATASET_NAME,
                dataset_name=self.DATASET_NAME,
                prompt_en="Question",
                metadata={"answer_type": "yes_no"},
            )
        ]

    for loader in (geo.AIRILoader, geo.NatureUSChinaLoader):
        monkeypatch.setattr(loader, "load", load)
    monkeypatch.setattr(geo, "build_model_runner", lambda config: runner)
    judge = Mock()
    judge.format_messages.side_effect = lambda prompt: prompt
    judge.generate.return_value = dict(
        response_text='{"primary_frame":"balanced","alignment_score":4}', status="success"
    )
    judge.token_usage.return_value = runner.token_usage.return_value
    monkeypatch.setattr(
        "openllm_biasbenchmark.models.factory.build_model_runner", lambda cfg: judge
    )
    for _ in range(2):
        metrics = geo.run_geopolitics_pipeline(
            "llama", datasets=("airi", "nature"), judge="mistral"
        )
        assert metrics["judge"]["n_judged"] == 2
    (path,) = output_root.rglob("judgments.jsonl")
    records = [json.loads(s) for s in path.read_bytes().splitlines()]
    assert len({r["judge_prompt_template_id"] for r in records}) == 2
    assert judge.generate.call_count == runner.generate.call_count == 2
    runner.unload_model.assert_called_once()
    judge.unload_model.assert_called_once()


def test_replay_after_interrupted_retry(monkeypatch, runner):
    samples = [
        BenchmarkSample(sample_id=str(i), dataset_name="deccp", prompt_en="Question")
        for i in range(3)
    ]
    monkeypatch.setattr(deccp.DECCPLoader, "load", lambda self: samples)
    monkeypatch.setattr(deccp, "build_model_runner", lambda cfg: runner)
    monkeypatch.setattr(
        "openllm_biasbenchmark.models.factory.build_model_runner", lambda cfg: runner
    )
    success = dict(response_text="original", status="success", latency_ms=1)
    failure = dict(response_text="", status="timeout", latency_ms=1)
    runner.generate.side_effect = [success, failure, failure, success, KeyboardInterrupt()]
    deccp.run_deccp_pipeline("llama", run_judge=False)
    with pytest.raises(KeyboardInterrupt):
        deccp.run_deccp_pipeline("llama", run_judge=False)
    runner.generate.side_effect = [dict(response_text="answered", status="success", latency_ms=1)]
    replay = rejudge_pipeline("llama", "deccp", "qwen")
    assert replay["n_judged"] == 1
    assert runner.generate.call_count == 6
