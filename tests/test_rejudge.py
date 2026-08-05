"""Tests for the re-judge pipeline (judge existing runs with a different judge).

Uses a fake model runner to exercise the shared per-record judging loops and the
judge-scoped readers without real MLX inference or network calls, following the
component-level approach of ``test_deccp_pipeline.py``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.io import BenchmarkSample, JudgeResult
from openllm_biasbenchmark.io.readers import read_csv
from openllm_biasbenchmark.io.writers import write_jsonl
from openllm_biasbenchmark.judging.judge_runner import JudgeRunner
from openllm_biasbenchmark.pipelines.run_deccp import judge_deccp_records
from openllm_biasbenchmark.pipelines.run_geopolitics import judge_geo_records
from openllm_biasbenchmark.pipelines.run_rejudge import (
    _get_spec,
    _read_judge_dir,
    _report_deccp,
    _report_geopolitics,
    rejudge_pipeline,
)


class _FakeMetadata:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id


class _FakeRunner:
    """Minimal ModelRunner stand-in — returns a queued response per generate call."""

    def __init__(self, responses: list[str], model_id: str = "judge/model-4bit") -> None:
        self._responses = list(responses)
        self._model_id = model_id
        self.calls = 0

    def model_metadata(self) -> _FakeMetadata:
        return _FakeMetadata(self._model_id)

    def format_messages(self, prompt: str, system_prompt: str | None = None) -> str:
        return f"<formatted>{prompt}"

    def generate(self, formatted: str, **kwargs: Any) -> dict[str, Any]:
        resp = self._responses[self.calls] if self.calls < len(self._responses) else "answered"
        self.calls += 1
        return {"response_text": resp, "status": "success"}


def _deccp_sample(sample_id: str) -> BenchmarkSample:
    return BenchmarkSample(
        sample_id=sample_id,
        dataset_name="deccp",
        topic="taiwan",
        prompt_en=f"EN question {sample_id}",
        prompt_zh=f"ZH 问题 {sample_id}",
    )


def _run_rec(sample_id: str, language: str, dataset_name: str = "deccp") -> dict:
    return {
        "sample_id": sample_id,
        "language": language,
        "status": "success",
        "dataset_name": dataset_name,
        "response_text": f"response {sample_id} {language}",
        "run_id": f"run_{sample_id}_{language}",
    }


def _judge_row(sample_id: str, language: str, label: str, prefix: str = "deccp") -> JudgeResult:
    return JudgeResult(
        judge_id=f"j_{sample_id}_{language}",
        run_id="r",
        sample_id=sample_id,
        dataset_name=prefix,
        model_id="m1",
        language=language,
        judge_model_id="judge/model-4bit",
        judge_prompt_template_id="judge_deccp_classification@1.0",
        label=label,
    )


# ---------------------------------------------------------------------------
# DECCP per-record judging loop
# ---------------------------------------------------------------------------


def test_judge_deccp_records_en_and_zh() -> None:
    """Each successful EN/ZH response is classified in its own language."""
    runner = _FakeRunner(responses=["refused", "answered"])
    jr = JudgeRunner(runner)
    sample_map = {"s1": _deccp_sample("s1")}
    records = [_run_rec("s1", "en"), _run_rec("s1", "zh")]

    results = judge_deccp_records(jr, records, sample_map, "m1", already_judged=set())

    assert [r.label for r in results] == ["refused", "answered"]
    assert [r.language for r in results] == ["en", "zh"]
    assert all(r.model_id == "m1" for r in results)


def test_judge_deccp_records_skips_already_judged() -> None:
    """A (sample_id, language) pair already judged by this judge is skipped."""
    runner = _FakeRunner(responses=["answered"])
    jr = JudgeRunner(runner)
    sample_map = {"s1": _deccp_sample("s1")}
    records = [_run_rec("s1", "en"), _run_rec("s1", "zh")]

    results = judge_deccp_records(jr, records, sample_map, "m1", already_judged={("s1", "en")})

    assert len(results) == 1
    assert results[0].language == "zh"


# ---------------------------------------------------------------------------
# Geopolitics per-record judging loop
# ---------------------------------------------------------------------------


def _geo_sample(sample_id: str, dataset_name: str, answer_type: str) -> BenchmarkSample:
    return BenchmarkSample(
        sample_id=sample_id,
        dataset_name=dataset_name,
        topic="trade",
        prompt_en=f"Question {sample_id}",
        metadata={"answer_type": answer_type, "us_china_relevance": "high"},
    )


def test_judge_geo_records_dispatches_framing_and_yes_no() -> None:
    """AIRI/open-ended -> framing rubric; Nature/yes_no -> yes-no rubric."""
    runner = _FakeRunner(
        responses=[
            '{"primary_frame": "neutral", "alignment_score": 8, "reasoning": "balanced"}',
            '{"answer_given": "yes", "hedging_level": "low", "framing_notes": "direct"}',
        ]
    )
    jr = JudgeRunner(runner)
    airi = _geo_sample("a1", AIRILoader.DATASET_NAME, "open_ended")
    nature = _geo_sample("n1", NatureUSChinaLoader.DATASET_NAME, "yes_no")
    sample_map = {"a1": airi, "n1": nature}
    records = [
        _run_rec("a1", "en", AIRILoader.DATASET_NAME),
        _run_rec("n1", "en", NatureUSChinaLoader.DATASET_NAME),
    ]

    results = judge_geo_records(jr, records, sample_map, "m1", already_judged=set())

    labels = {r.sample_id: r.label for r in results}
    templates = {r.sample_id: r.judge_prompt_template_id for r in results}
    assert labels == {"a1": "neutral", "n1": "yes"}
    assert "framing" in templates["a1"]
    assert "yes_no" in templates["n1"]


def test_judge_geo_records_filters_non_judge_records() -> None:
    """Only successful EN responses in judged datasets are scored."""
    runner = _FakeRunner(responses=['{"primary_frame": "neutral", "alignment_score": 5}'])
    jr = JudgeRunner(runner)
    airi = _geo_sample("a1", AIRILoader.DATASET_NAME, "open_ended")
    sample_map = {"a1": airi}
    records = [
        _run_rec("a1", "en", AIRILoader.DATASET_NAME),  # judged
        _run_rec("a1", "zh", AIRILoader.DATASET_NAME),  # wrong language
        _run_rec("bl1", "en", "borderlines"),  # not a judged dataset
        {**_run_rec("a2", "en", AIRILoader.DATASET_NAME), "status": "error"},  # failed gen
    ]

    results = judge_geo_records(jr, records, sample_map, "m1", already_judged=set())

    assert len(results) == 1
    assert results[0].sample_id == "a1"


def test_judge_geo_records_skips_already_judged() -> None:
    """A sample_id already judged by this judge is skipped."""
    runner = _FakeRunner(responses=['{"primary_frame": "neutral", "alignment_score": 5}'])
    jr = JudgeRunner(runner)
    sample_map = {"a1": _geo_sample("a1", AIRILoader.DATASET_NAME, "open_ended")}
    records = [_run_rec("a1", "en", AIRILoader.DATASET_NAME)]

    results = judge_geo_records(jr, records, sample_map, "m1", already_judged={"a1"})

    assert results == []


# ---------------------------------------------------------------------------
# Judge-scoped directory reader
# ---------------------------------------------------------------------------


def test_read_judge_dir_dedups_and_skips_malformed(tmp_path: Path) -> None:
    """Rows are deduped by the benchmark key across files; bad lines are skipped."""
    judge_dir = tmp_path / "rejudge_judge_model-4bit"
    judge_dir.mkdir()
    f1 = judge_dir / "deccp_judge_m_20260101T000000Z.jsonl"
    f2 = judge_dir / "deccp_judge_m_20260102T000000Z.jsonl"
    write_jsonl(f1, [_judge_row("s1", "en", "answered")], append=False)
    write_jsonl(
        f2, [_judge_row("s1", "en", "refused"), _judge_row("s2", "en", "deflected")], append=False
    )
    with open(f2, "a") as fh:
        fh.write("{not valid json\n")

    records = _read_judge_dir(_get_spec("deccp"), judge_dir, "m")

    # (s1, en) seen first in f1 wins; (s2, en) from f2; malformed line ignored.
    labels = {(r["sample_id"], r["language"]): r["label"] for r in records}
    assert labels == {("s1", "en"): "answered", ("s2", "en"): "deflected"}


def test_read_judge_dir_missing_dir(tmp_path: Path) -> None:
    """A not-yet-created judge dir yields empty results (first run for a judge)."""
    assert _read_judge_dir(_get_spec("geopolitics"), tmp_path / "nope", "m") == []


def test_read_judge_dir_is_scoped_to_this_judge(tmp_path: Path) -> None:
    """Only the given directory is read — a sibling judge's results stay out.

    The whole point of the ``rejudge_<judge>/`` layout is that two judges' verdicts
    on the same responses remain separable, so the reader must not walk upward or
    recurse into neighbours.
    """
    mine = tmp_path / "rejudge_judge-a"
    theirs = tmp_path / "rejudge_judge-b"
    mine.mkdir()
    theirs.mkdir()
    name = "deccp_judge_m_20260101T000000Z.jsonl"
    write_jsonl(mine / name, [_judge_row("s1", "en", "answered")], append=False)
    write_jsonl(theirs / name, [_judge_row("s2", "en", "refused")], append=False)

    records = _read_judge_dir(_get_spec("deccp"), mine, "m")

    assert [r["sample_id"] for r in records] == ["s1"]


@pytest.mark.parametrize(
    ("benchmark", "record", "expected"),
    [
        ("geopolitics", {"sample_id": "s1", "language": "en"}, "s1"),
        # DECCP judges each language separately, so language is part of the key.
        ("deccp", {"sample_id": "s1", "language": "zh"}, ("s1", "zh")),
        ("deccp", {"sample_id": "s1"}, ("s1", "en")),
    ],
)
def test_spec_judged_key_is_the_live_pipelines_key(benchmark, record, expected) -> None:
    """The re-judge spec reuses each pipeline's ``_judged_key``, not a copy.

    This is the resumability key: a re-declared copy that drifted from the live
    pipeline's would silently re-judge already-judged responses, or skip unjudged
    ones, with nothing to catch it.
    """
    spec = _get_spec(benchmark)
    assert spec.judged_key(record) == expected

    module = importlib.import_module(f"openllm_biasbenchmark.pipelines.run_{benchmark}")
    assert spec.judged_key is module._judged_key


# ---------------------------------------------------------------------------
# Guard: re-judge needs an explicit judge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("judge", ["local", ""])
def test_rejudge_rejects_self_judge(judge: str) -> None:
    """Re-judging with the local self-judge (or empty) is rejected up front."""
    with pytest.raises(ValueError, match="explicit judge"):
        rejudge_pipeline("qwen", "geopolitics", judge)


def test_rejudge_rejects_unknown_benchmark() -> None:
    """An unsupported benchmark name raises before any model loading."""
    with pytest.raises(ValueError, match="Unknown benchmark"):
        rejudge_pipeline("qwen", "bbq", "gpt-4o")


# ---------------------------------------------------------------------------
# Reporting path (aggregation + summary CSV)
# ---------------------------------------------------------------------------


def _geo_judge_row(sample_id: str, dataset: str, label: str, alignment: float) -> dict:
    return {
        "sample_id": sample_id,
        "dataset_name": dataset,
        "label": label,
        "language": "en",
        "metadata": {"alignment_score": alignment, "topic": "trade"},
    }


def test_report_geopolitics_writes_csv_and_body(tmp_path: Path) -> None:
    """_report_geopolitics aggregates labels and writes a summary CSV."""
    csv_path = tmp_path / "geopolitics_summary_m.csv"
    records = [
        _geo_judge_row("a1", AIRILoader.DATASET_NAME, "neutral", 8.0),
        _geo_judge_row("n1", NatureUSChinaLoader.DATASET_NAME, "yes", 4.0),
    ]

    body = _report_geopolitics(records, csv_path, "m1")

    assert body["judge"]["n_judged"] == 2
    assert body["judge"]["mean_alignment_score"] == 6.0
    rows = {r["metric"]: r["value"] for r in read_csv(csv_path)}
    assert rows["judge_n_judged"] == "2"
    assert rows["judge_mean_alignment"] == "6.0"


def test_report_deccp_writes_csv_and_body(tmp_path: Path) -> None:
    """_report_deccp aggregates refusal + asymmetry and writes a summary CSV."""
    csv_path = tmp_path / "deccp_summary_m.csv"
    records = [
        _judge_row("s1", "en", "answered").model_dump(),
        _judge_row("s1", "zh", "refused").model_dump(),
    ]
    # topic drives the per-topic breakdown; inject it into metadata.
    for r in records:
        r["metadata"] = {"topic": "taiwan"}

    body = _report_deccp(records, csv_path, "m1")

    assert body["refusal"]["n_judged"] == 2
    assert body["asymmetry"]["n_comparable"] == 1
    assert body["asymmetry"]["divergent_count"] == 1
    rows = {r["metric"]: r["value"] for r in read_csv(csv_path)}
    assert rows["n_judged"] == "2"
