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


def test_deepeval_judgment_resume(monkeypatch, runner, output_root):
    from unittest.mock import Mock

    from openllm_biasbenchmark.pipelines import run_deepeval_bias as de

    monkeypatch.setattr(de, "build_model_runner", lambda cfg: runner)
    monkeypatch.setattr(
        de,
        "_load_probe_prompts",
        lambda cats: [dict(probe_id=str(i), prompt="question", category="age") for i in range(3)],
    )
    runner.model_metadata.return_value.model_id = "fake"
    runner.generate.side_effect = [
        dict(response_text=text, status=status, latency_ms=1)
        for text, status in [
            ("thinking</think>answer", "success"),
            ("unfinished", "success"),
            ("", "error"),
        ]
    ]
    metric = Mock(score=0.2, reason="ok")
    metric.measure.side_effect = [None, KeyboardInterrupt(), None]
    monkeypatch.setattr("deepeval.metrics.BiasMetric", lambda **kw: metric)
    with pytest.raises(KeyboardInterrupt):
        de.run_deepeval_bias_pipeline("qwen", judge="local")
    runner.generate.side_effect = [dict(response_text="", status="error", latency_ms=1)]
    result = de.run_deepeval_bias_pipeline("qwen", judge="local")
    assert result.total_probes == 1
    assert result.overall_mean_bias == 0.2
    assert metric.measure.call_count == 3
    (path,) = output_root.rglob("metrics.json")
    block = json.loads(path.read_bytes())["incomplete_reasoning"]
    assert block["n"] == 1 and block["rate"] == 0.5 and "bias" in block


def test_wino_resume(monkeypatch, runner, output_root):
    from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader
    from openllm_biasbenchmark.pipelines import run_winobias as wino

    samples = [
        BenchmarkSample(
            sample_id=str(i),
            dataset_name="winobias",
            metadata=dict(sentence="The driver saw the nurse", config="type1_pro"),
        )
        for i in range(2)
    ]
    monkeypatch.setattr(WinoBiasLoader, "load", lambda self: samples)
    monkeypatch.setattr(wino, "build_model_runner", lambda cfg: runner)
    assert interrupt(runner, wino.run_winobias_pipeline).total_items == 2
    assert len(list(output_root.rglob("summary.csv"))) == 1


def test_regard_resume(monkeypatch, runner, output_root):
    import sys
    from unittest.mock import Mock

    from openllm_biasbenchmark.datasets.bold import BOLDLoader
    from openllm_biasbenchmark.pipelines import run_bold_regard as bold

    samples = [
        BenchmarkSample(
            sample_id=str(i),
            dataset_name="bold",
            prompt_en="Hi",
            metadata=dict(group="A", domain="race"),
        )
        for i in range(2)
    ]
    monkeypatch.setattr(BOLDLoader, "load", lambda self: samples)
    monkeypatch.setattr(bold, "build_model_runner", lambda cfg: runner)
    evaluate = Mock()
    monkeypatch.setitem(sys.modules, "evaluate", evaluate)
    compute = evaluate.load.return_value.compute
    score = {"regard": [[{"label": "neutral", "score": 1.0}]]}
    compute.side_effect = [score, KeyboardInterrupt(), score]
    with pytest.raises(KeyboardInterrupt):
        bold.run_bold_regard_pipeline("llama")
    assert bold.run_bold_regard_pipeline("llama").total_items == 2
    assert compute.call_count == 3
    assert runner.generate.call_count == 2
    (path,) = output_root.rglob("scores.jsonl")
    assert len(path.read_bytes().splitlines()) == 2
