from unittest.mock import Mock

import pytest

from openllm_biasbenchmark import config
from openllm_biasbenchmark.models.base import ModelRunner


@pytest.fixture(autouse=True)
def output_root(tmp_path, monkeypatch):
    root = tmp_path / "outputs"
    monkeypatch.setenv("OUTPUT_DIR", str(root))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "load_dotenv", lambda path, **kwargs: False)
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
