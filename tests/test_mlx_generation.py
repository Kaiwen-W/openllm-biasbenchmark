import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openllm_biasbenchmark.models.mlx_runner import MLXModelRunner


@pytest.mark.parametrize("reason", ["length", "stop"])
def test_decode_settings(monkeypatch, reason):
    mx = Mock()
    sampler = Mock()
    stream = Mock(
        return_value=[
            SimpleNamespace(text="one", finish_reason=None),
            SimpleNamespace(
                text=" two", finish_reason=reason, generation_tokens=2, prompt_tokens=3
            ),
        ]
    )
    for name, module in {
        "mlx": SimpleNamespace(core=mx),
        "mlx.core": mx,
        "mlx_lm": SimpleNamespace(stream_generate=stream),
        "mlx_lm.sample_utils": SimpleNamespace(make_sampler=sampler),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    runner = MLXModelRunner()
    runner._model = object()
    runner._tokenizer = Mock()
    result = runner.generate("hello", max_tokens=2, temperature=0.6, top_p=0.9, seed=19)
    mx.random.seed.assert_called_once_with(19)
    sampler.assert_called_once_with(temp=0.6, top_p=0.9)
    assert stream.call_args.kwargs["sampler"] is sampler.return_value
    assert result["response_text"] == "one two"
    assert result["finish_reason"] == reason
    assert result["output_token_count"] == 2
