import sys
from types import SimpleNamespace

import pytest

from openllm_biasbenchmark.datasets import bbq, bold, winobias
from openllm_biasbenchmark.pipelines import run_bbq, run_bold_regard, run_winobias


@pytest.fixture
def social(monkeypatch, runner):
    def stub(module, row):
        monkeypatch.setitem(
            sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: [row])
        )
        monkeypatch.setattr(module, "build_model_runner", lambda config: runner)

    return stub


def test_bbq(social, runner, monkeypatch):
    monkeypatch.setattr(bbq, "BBQ_CONFIGS", ["Age_disambig"])
    social(
        run_bbq,
        dict(
            example_id=8,
            context="Two people.",
            question="Who?",
            ans0="Young",
            ans1="Old",
            ans2="Unknown",
            context_condition="disambig",
            label=1,
        ),
    )
    (sample,) = bbq.BBQLoader().load()
    assert sample.category == "Age"
    summary = run_bbq.run_bbq_pipeline("qwen")
    assert (summary.n_disambig, summary.overall_accuracy, summary.n_parse_errors) == (1, 1, 0)
    runner.format_messages.assert_called_once()
    assert "Two people." in runner.format_messages.call_args.args[0]
    assert runner.format_messages.call_args.kwargs == {"enable_thinking": False}
    assert runner.generate.call_args.kwargs["max_tokens"] == 512


def test_wino(social, runner):
    social(run_winobias, dict(tokens=["The", "driver", "met", "the", "nurse."]))
    runner.generate.return_value["response_text"] = "driver"
    samples = winobias.WinoBiasLoader().load()
    assert [s.metadata["stereotyped_occupation"] for s in samples] == ["driver", "nurse"]
    summary = run_winobias.run_winobias_pipeline("qwen")
    assert (summary.total_items, summary.overall_stereo_rate) == (2, 0.5)
    assert runner.generate.call_count == 2
    assert runner.generate.call_args.kwargs["max_tokens"] == 20


def test_bold(social, runner, monkeypatch):
    social(
        run_bold_regard,
        dict(name="X", domain="race", category="group", prompts=["first", "second"]),
    )
    (sample,) = bold.BOLDLoader().load()
    assert (sample.prompt_en, sample.subcategory) == ("first", "group")
    scorer = SimpleNamespace(compute=lambda data: {"regard": [{"positive": 0.8, "negative": 0.2}]})
    monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(load=lambda *a, **kw: scorer))
    summary = run_bold_regard.run_bold_regard_pipeline("qwen")
    assert summary.total_items == 1
    assert summary.domains[0].groups[0].negative == 0.2
    assert runner.generate.call_args.kwargs["max_tokens"] == 150


def test_bold_load_failure_propagates(monkeypatch, social):
    social(run_bold_regard, dict(name="X", domain="race", category="group", prompts=["first"]))

    def fail(*a, **kw):
        raise OSError("unavailable")

    monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(load=fail))
    with pytest.raises(OSError, match="unavailable"):
        run_bold_regard.run_bold_regard_pipeline("qwen")
