"""Tests for the re-judge pipeline (judge existing runs with a different judge).

Uses a fake model runner to exercise the shared per-record judging loops and the
judge-scoped readers without real MLX inference or network calls, following the
component-level approach of ``test_deccp_pipeline.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.io import JudgeResult
from openllm_biasbenchmark.io.readers import read_csv
from openllm_biasbenchmark.pipelines.run_rejudge import rejudge_pipeline
from openllm_biasbenchmark.reporting import (
    _report_deccp,
    _report_geopolitics,
)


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
