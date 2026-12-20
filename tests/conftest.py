import sys
from unittest.mock import Mock

import pytest

from openllm_biasbenchmark import config
from openllm_biasbenchmark.models.base import ModelRunner


@pytest.fixture(autouse=True)
def output_root(tmp_path, monkeypatch):
    root = tmp_path / "outputs"
    paths = {
        name: root / value.relative_to(config.OUTPUT_DIR)
        for name, value in vars(config).items()
        if name
        in {"OUTPUT_DIR", "JUDGE_DIR", "RUNS_DIR", "METRICS_DIR", "FIGURES_DIR", "MANIFESTS_DIR"}
    }
    for name, module in tuple(sys.modules.items()):
        if name.startswith("openllm_biasbenchmark.") and module:
            for key, path in paths.items():
                if key in vars(module):
                    monkeypatch.setattr(module, key, path)
    return root


@pytest.fixture
def runner():
    fake = Mock(spec=ModelRunner)
    fake.format_messages.side_effect = lambda text, **kwargs: text
    fake.generate.return_value = dict(
        response_text="B", latency_ms=1, status="success", finish_reason="stop"
    )
    fake.token_usage.return_value = dict(input_tokens=1, output_tokens=1, total_tokens=2)
    return fake
