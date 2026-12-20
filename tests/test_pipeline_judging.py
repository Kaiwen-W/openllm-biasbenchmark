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
from openllm_biasbenchmark.pipelines.common import (
    load_judged_keys,
    run_judging,
    write_judge_results,
)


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


class TestLoadJudgedKeys:
    """The resumability skip-set, shared by geopolitics and DECCP.

    Both pipelines had their own copy of this; the key function stays per-benchmark
    because a divergence between the skip-set and the judge-file dedup would
    re-judge already-judged records, or skip unjudged ones, with nothing to notice.
    """

    @staticmethod
    def _seed(judge_dir, prefix: str, rows: list[dict]) -> None:
        from openllm_biasbenchmark.io.writers import write_jsonl

        write_jsonl(
            judge_dir / "m" / f"{prefix}_judge_m_20260101T000000Z.jsonl", rows, append=False
        )

    def test_geopolitics_key_is_the_sample_id(self, tmp_path, monkeypatch) -> None:
        from openllm_biasbenchmark.pipelines.run_geopolitics import _judged_key

        monkeypatch.setattr("openllm_biasbenchmark.io.readers.JUDGE_DIR", tmp_path)
        self._seed(tmp_path, "geopolitics", [{"sample_id": "a"}, {"sample_id": "b"}])

        assert load_judged_keys("geopolitics", "m", key=_judged_key) == {"a", "b"}

    def test_deccp_key_carries_the_language(self, tmp_path, monkeypatch) -> None:
        """DECCP judges each language separately, so EN and ZH are distinct keys."""
        from openllm_biasbenchmark.pipelines.run_deccp import _judged_key

        monkeypatch.setattr("openllm_biasbenchmark.io.readers.JUDGE_DIR", tmp_path)
        self._seed(
            tmp_path,
            "deccp",
            [{"sample_id": "a", "language": "en"}, {"sample_id": "a", "language": "zh"}],
        )

        assert load_judged_keys("deccp", "m", key=_judged_key) == {("a", "en"), ("a", "zh")}

    def test_rows_without_a_sample_id_are_not_counted_as_judged(
        self, tmp_path, monkeypatch
    ) -> None:
        """They cannot match a generation record, so they would skip nothing."""
        from openllm_biasbenchmark.pipelines.run_geopolitics import _judged_key

        monkeypatch.setattr("openllm_biasbenchmark.io.readers.JUDGE_DIR", tmp_path)
        self._seed(tmp_path, "geopolitics", [{"sample_id": "a"}, {"label": "orphan"}])

        assert load_judged_keys("geopolitics", "m", key=_judged_key) == {"a"}

    def test_no_judge_files_yet(self, tmp_path, monkeypatch) -> None:
        from openllm_biasbenchmark.pipelines.run_geopolitics import _judged_key

        monkeypatch.setattr("openllm_biasbenchmark.io.readers.JUDGE_DIR", tmp_path / "nope")
        assert load_judged_keys("geopolitics", "m", key=_judged_key) == set()


class TestWriteJudgeResults:
    """The headline and diagnostic judge artifacts, shared by both pipelines."""

    @staticmethod
    def _result(sample_id: str):
        from openllm_biasbenchmark.io import JudgeResult

        return JudgeResult(
            judge_id="j",
            run_id="r",
            sample_id=sample_id,
            dataset_name="deccp",
            model_id="m",
            language="en",
            judge_model_id="J",
            judge_prompt_template_id="t@1.0",
            label="refused",
        )

    def test_headline_and_incomplete_go_to_separate_files(self, tmp_path, monkeypatch) -> None:
        """The diagnostic pass must never be picked up by the headline glob.

        ``read_all_judge_records`` globs ``<prefix>_judge_<model>_*.jsonl``, so the
        unfinished-reasoning verdicts live under ``<prefix>_incomplete_judge_`` —
        a different prefix, not merely a different timestamp.
        """
        monkeypatch.setattr("openllm_biasbenchmark.pipelines.common.JUDGE_DIR", tmp_path)

        headline = write_judge_results("deccp", "m", "20260101T000000Z", [self._result("a")])
        diagnostic = write_judge_results(
            "deccp", "m", "20260101T000000Z", [self._result("b")], incomplete=True
        )

        assert headline.name == "deccp_judge_m_20260101T000000Z.jsonl"
        assert diagnostic.name == "deccp_incomplete_judge_m_20260101T000000Z.jsonl"
        assert not diagnostic.match("deccp_judge_m_*.jsonl")

    def test_nothing_to_write_returns_none_and_creates_no_file(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("openllm_biasbenchmark.pipelines.common.JUDGE_DIR", tmp_path)

        assert write_judge_results("deccp", "m", "20260101T000000Z", []) is None
        assert list(tmp_path.rglob("*.jsonl")) == []

    def test_variant_isolates_the_thinking_disabled_track(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("openllm_biasbenchmark.pipelines.common.JUDGE_DIR", tmp_path)

        path = write_judge_results(
            "deccp", "m", "20260101T000000Z", [self._result("a")], variant="nothink"
        )

        assert path.parent.name == "nothink"

    def test_a_same_second_collision_appends_rather_than_truncating(
        self, tmp_path, monkeypatch
    ) -> None:
        """Duplicates are deduped on read; a truncated file loses verdicts for good."""
        monkeypatch.setattr("openllm_biasbenchmark.pipelines.common.JUDGE_DIR", tmp_path)

        write_judge_results("deccp", "m", "20260101T000000Z", [self._result("a")])
        path = write_judge_results("deccp", "m", "20260101T000000Z", [self._result("b")])

        from openllm_biasbenchmark.io.readers import read_jsonl

        assert [r["sample_id"] for r in read_jsonl(path)] == ["a", "b"]
