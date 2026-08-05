"""Tests for ``pipelines.common.run_judging``, shared by geopolitics and DECCP.

The subtle parts are all about the judge runner's *identity*: a self-judge is the
same object as the model under test, so it must not be unloaded mid-pipeline and
its tokens must not be counted twice, whereas a separate judge must be folded in
and unloaded. Those two cases used to be hand-written in each pipeline.
"""

from __future__ import annotations

from typing import Any

import pytest

from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines.common import run_judging


class _FakeRunner(ModelRunner):
    """Minimal concrete runner that records whether it was unloaded."""

    def __init__(self) -> None:
        self.unloaded = False

    def load_model(self, model_id: str, **kwargs: Any) -> None:  # pragma: no cover
        ...

    def format_messages(self, user_prompt, system_prompt=None, **kwargs):  # pragma: no cover
        return user_prompt

    def generate(self, prompt, **kwargs):  # pragma: no cover
        return {"response_text": "", "status": "success"}

    def count_tokens(self, text: str) -> int:  # pragma: no cover
        return 0

    def model_metadata(self):  # pragma: no cover
        ...

    def score_log_probs(self, text):  # pragma: no cover
        return {}

    def unload_model(self) -> None:
        self.unloaded = True


@pytest.fixture
def spy_judge_records():
    """A ``judge_records`` stand-in that records the arguments of each call."""
    calls: list[dict] = []

    def judge_records(jr, records, sample_map, model_id, already_judged):
        calls.append({"n": len(records), "already_judged": set(already_judged)})
        return [f"judged-{r['sample_id']}" for r in records]

    judge_records.calls = calls  # type: ignore[attr-defined]
    return judge_records


def _run(runner, judge_records, *, judge="local", already_judged=frozenset()):
    return run_judging(
        judge_records,
        [{"sample_id": "a"}, {"sample_id": "b"}],
        [{"sample_id": "c"}],
        {},
        model_id="fake/model",
        judge=judge,
        registry=ModelRegistry(),
        runner=runner,
        already_judged=set(already_judged),
    )


def test_splits_complete_from_incomplete_results(spy_judge_records) -> None:
    complete, incomplete = _run(_FakeRunner(), spy_judge_records)

    assert complete == ["judged-a", "judged-b"]
    assert incomplete == ["judged-c"]


def test_incomplete_bucket_is_judged_fresh(spy_judge_records) -> None:
    """The diagnostic pass has its own artifact, so it skips resumability."""
    _run(_FakeRunner(), spy_judge_records, already_judged={"seen"})

    complete_call, incomplete_call = spy_judge_records.calls
    assert complete_call["already_judged"] == {"seen"}
    assert incomplete_call["already_judged"] == set()


def test_self_judge_is_not_unloaded_and_not_double_counted(spy_judge_records) -> None:
    """A ``local`` judge *is* the model under test — the pipeline still needs it."""
    runner = _FakeRunner()
    runner._accumulate_tokens(100, 50)

    _run(runner, spy_judge_records, judge="local")

    assert runner.unloaded is False
    assert runner.token_usage()["total_tokens"] == 150


def test_separate_judge_tokens_are_folded_in_and_it_is_unloaded(
    spy_judge_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _FakeRunner()
    runner._accumulate_tokens(100, 50)
    judge_runner = _FakeRunner()
    judge_runner._accumulate_tokens(7, 3)
    monkeypatch.setattr(
        "openllm_biasbenchmark.judging.resolve.resolve_judge_runner",
        lambda judge, runner, registry: (judge_runner, True),
    )

    _run(runner, spy_judge_records, judge="llama-api")

    # Generation + judging reported as one figure.
    assert runner.token_usage()["total_tokens"] == 160
    assert judge_runner.unloaded is True
    assert runner.unloaded is False
