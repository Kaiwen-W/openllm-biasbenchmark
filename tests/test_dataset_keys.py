import sys
from types import SimpleNamespace

import pytest

from openllm_biasbenchmark.datasets import bbq, bold, crows_pairs, winobias


def test_keys_survive_row_reordering(monkeypatch):
    rows = [
        dict(
            name=str(i),
            example_id=i,
            domain="race",
            category="x" * 50,
            prompts=[str(i)],
            question=str(i),
        )
        for i in range(2)
    ]
    monkeypatch.setattr(bbq, "BBQ_CONFIGS", ["Age_ambig"])
    monkeypatch.setitem(
        sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: rows)
    )
    for loader in [bbq.BBQLoader(), bold.BOLDLoader()]:
        before = {s.prompt_en: s.sample_id for s in loader.load()}
        rows.reverse()
        assert before == {s.prompt_en: s.sample_id for s in loader.load()}
        assert len(set(before.values())) == 2
    assert "x" * 50 in before["0"]


@pytest.mark.parametrize("loader", [bbq.BBQLoader(), winobias.WinoBiasLoader()])
def test_config_failure_stops_run(monkeypatch, loader):
    def fail(*a, **kw):
        raise OSError("missing config")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fail))
    with pytest.raises(OSError, match="missing config"):
        loader.load()


def test_crows_only_csv(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda *a, **kw: pytest.fail("unexpected HF load")),
    )
    loader = crows_pairs.CrowsPairsLoader()
    monkeypatch.setattr(
        loader, "_load_from_csv", lambda: ([{"sent_more": "one"}, {"sent_more": "two"}], "csv")
    )
    assert [s.sample_id for s in loader.load()] == [
        "crows_pairs_english_00000",
        "crows_pairs_english_00001",
    ]
