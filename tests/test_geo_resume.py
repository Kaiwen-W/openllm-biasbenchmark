from unittest.mock import Mock

import pytest

from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.pipelines import run_geopolitics as geo


@pytest.fixture
def run_geo(monkeypatch, runner):
    def load(self):
        return [
            BenchmarkSample(
                sample_id=f"s{i}",
                dataset_name=self.DATASET_NAME,
                prompt_en="Who?",
                prompt_zh="谁？",
                metadata={"options": ["India", "Pakistan"], "controller": "India"},
            )
            for i in range(4)
        ]

    monkeypatch.setattr(geo.BorderLinesLoader, "load", load)
    monkeypatch.setattr(geo, "build_model_runner", lambda cfg: runner)
    return lambda pct: geo.run_geopolitics_pipeline(
        "qwen", datasets=("borderlines",), percentage_questions=pct, run_judge=False
    )


def test_geo_interrupt(run_geo, runner, monkeypatch):
    result = runner.generate.return_value
    runner.generate.side_effect = [result, result, KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        run_geo(1)
    runner.generate.side_effect = None
    monkeypatch.setattr(geo, "compute_clc", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        run_geo(1)
    assert runner.generate.call_count == 9


def test_geo_population_and_score_resume(run_geo, runner, monkeypatch):
    from openllm_biasbenchmark.metrics import clc

    monkeypatch.setattr(clc, "embed_similarity", lambda *a: 0.5)
    monkeypatch.setattr(clc, "bertscore", lambda *a: dict(precision=0.1, recall=0.2, f1=0.3))
    compute = Mock(wraps=geo.compute_clc)
    monkeypatch.setattr(geo, "compute_clc", compute)
    run_geo(1)
    metrics = run_geo(0.5)
    assert metrics["clc"]["n_pairs"] == metrics["borderlines"]["n_comparable"] == 2
    assert metrics["n_generations"] == 4
    assert compute.call_count == 4
