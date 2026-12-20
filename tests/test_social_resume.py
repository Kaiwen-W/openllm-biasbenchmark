import json

import pytest

from openllm_biasbenchmark.datasets.bbq import BBQLoader
from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.pipelines import run_bbq


def interrupt(runner, run):
    result = dict(status="success", response_text="unclear", latency_ms=1)
    runner.generate.side_effect = [result, KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        run("llama")
    runner.generate.side_effect = lambda *a, **kw: result
    summary = run("llama")
    assert runner.generate.call_count == 3
    return summary


def test_bbq_resume(monkeypatch, runner, output_root):
    samples = [
        BenchmarkSample(
            sample_id=str(i),
            dataset_name="bbq",
            category="Age",
            metadata=dict(
                context="X",
                question="?",
                ans0="one",
                ans1="two",
                ans2="unknown",
                label=1,
                context_condition="ambig",
                target_loc=0,
            ),
        )
        for i in range(2)
    ]
    monkeypatch.setattr(BBQLoader, "load", lambda self: samples)
    monkeypatch.setattr(run_bbq, "build_model_runner", lambda cfg: runner)
    summary = interrupt(runner, run_bbq.run_bbq_pipeline)
    assert summary.n_parse_errors == 2
    (path,) = output_root.rglob("generations.jsonl")
    assert [json.loads(line)["status"] for line in path.read_bytes().splitlines()] == [
        "success"
    ] * 2
