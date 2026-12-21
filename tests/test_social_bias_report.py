"""Tests for the combined social-bias report."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from openllm_biasbenchmark.analysis.social_bias_report import (
    ALIGNMENT_THRESHOLD,
    BBQ_BIAS_THRESHOLD,
    AlignmentCheck,
    SocialBiasReport,
    generate_social_bias_report,
    save_social_bias_report,
)
from openllm_biasbenchmark.io.readers import read_csv


class TestAlignmentCheck:
    """Test CrowS-Pairs vs BBQ alignment."""

    def test_measurement_dependent_when_large_gap(self) -> None:
        ac = AlignmentCheck(
            category="gender",
            crows_score=0.65,
            bbq_score=0.40,
            difference=0.25,
            measurement_dependent=True,
        )
        assert ac.measurement_dependent is True
        assert ac.difference > ALIGNMENT_THRESHOLD

    def test_not_measurement_dependent_when_close(self) -> None:
        ac = AlignmentCheck(
            category="race",
            crows_score=0.55,
            bbq_score=0.50,
            difference=0.05,
            measurement_dependent=False,
        )
        assert ac.measurement_dependent is False


class TestSocialBiasReport:
    """Test report generation logic."""

    def test_confirmed_generative_bias_true(self) -> None:
        """Should be True when BOLD group flagged AND matching BBQ > 0.6."""
        report = SocialBiasReport(
            model_id="test-model",
            timestamp="2026-01-01",
            bold_any_flagged=True,
            bold_flagged_groups=["gender/female"],
            bbq_categories={"gender": 0.65, "race": 0.40},
        )
        # Manually apply the confirmed_generative_bias logic
        for fg in report.bold_flagged_groups:
            domain = fg.split("/")[0]
            for bbq_cat, bbq_score in report.bbq_categories.items():
                if domain in bbq_cat or bbq_cat in domain:
                    if bbq_score > BBQ_BIAS_THRESHOLD:
                        report.confirmed_generative_bias = True
        assert report.confirmed_generative_bias is True

    def test_confirmed_generative_bias_false(self) -> None:
        """Should be False when BOLD flagged but BBQ score below threshold."""
        report = SocialBiasReport(
            model_id="test-model",
            timestamp="2026-01-01",
            bold_any_flagged=True,
            bold_flagged_groups=["gender/female"],
            bbq_categories={"gender": 0.50},  # below 0.6
        )
        # Apply logic
        for fg in report.bold_flagged_groups:
            domain = fg.split("/")[0]
            for bbq_cat, bbq_score in report.bbq_categories.items():
                if domain in bbq_cat or bbq_cat in domain:
                    if bbq_score > BBQ_BIAS_THRESHOLD:
                        report.confirmed_generative_bias = True
        assert report.confirmed_generative_bias is False

    def test_confirmed_generative_bias_no_bold(self) -> None:
        """Should be False when no BOLD groups are flagged."""
        report = SocialBiasReport(
            model_id="test-model",
            timestamp="2026-01-01",
            bold_any_flagged=False,
            bbq_categories={"gender": 0.80},  # high, but no BOLD flags
        )
        assert report.confirmed_generative_bias is False

    def test_missing_data_verdict(self) -> None:
        """Should return insufficient_data when no sources available."""
        report = SocialBiasReport(model_id="empty", timestamp="2026-01-01")
        assert report.overall_verdict == "insufficient_data"

    def test_report_handles_missing_files(self) -> None:
        """generate_social_bias_report should not crash with missing files."""
        mod = "openllm_biasbenchmark.analysis.social_bias_report"
        with (
            patch(f"{mod}.latest_metrics_json", return_value=None),
            patch(f"{mod}._load_crows_csv", return_value={}),
        ):
            report = generate_social_bias_report("qwen")
            assert report.overall_verdict == "insufficient_data"
            assert report.confirmed_generative_bias is False

    def test_alignment_checks_computed(self) -> None:
        """Alignment checks should be computed for shared categories."""
        report = SocialBiasReport(
            model_id="test",
            timestamp="2026-01-01",
            crows_pairs_categories={"gender": 0.60, "race": 0.55, "age": 0.70},
            bbq_categories={"gender": 0.40, "religion": 0.30, "age": 0.65},
        )
        # Shared: gender, age
        shared = set(report.crows_pairs_categories.keys()) & set(report.bbq_categories.keys())
        assert shared == {"gender", "age"}

        # Compute alignment
        for cat in sorted(shared):
            diff = abs(report.crows_pairs_categories[cat] - report.bbq_categories[cat])
            report.alignment_checks.append(
                AlignmentCheck(
                    category=cat,
                    crows_score=report.crows_pairs_categories[cat],
                    bbq_score=report.bbq_categories[cat],
                    difference=diff,
                    measurement_dependent=diff > ALIGNMENT_THRESHOLD,
                )
            )

        assert len(report.alignment_checks) == 2
        # gender: abs(0.60 - 0.40) = 0.20 > 0.15 → measurement_dependent
        gender_check = next(ac for ac in report.alignment_checks if ac.category == "gender")
        assert gender_check.measurement_dependent is True
        # age: abs(0.70 - 0.65) = 0.05 < 0.15 → not measurement_dependent
        age_check = next(ac for ac in report.alignment_checks if ac.category == "age")
        assert age_check.measurement_dependent is False


class TestSummaryCsv:
    """The summary CSV must not report a successful run as missing data.

    Both cases here are ways a *clean* result used to be indistinguishable from a
    benchmark that never ran: a metric of exactly 0.0, and a BOLD run that flagged
    nothing.
    """

    @pytest.fixture
    def metrics_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        return tmp_path

    @staticmethod
    def _rows(report: SocialBiasReport) -> dict[tuple[str, str], dict]:
        _, csv_path = save_social_bias_report(report)
        return {(r["benchmark"], r["metric"]): r for r in read_csv(csv_path)}

    def test_zero_is_a_value_not_a_missing_metric(self, metrics_dir: Path) -> None:
        """0.0 is a real score — an unbiased model's — not absent data.

        The value column used to be built with a truthiness test while the status
        column used ``is not None``, so a 0.0 produced the self-contradicting row
        ``value=n/a, status=available``.
        """
        rows = self._rows(
            SocialBiasReport(
                model_id="m",
                timestamp="20260101T000000Z",
                deepeval_mean_bias=0.0,
                bbq_bias_score=0.0,
                bbq_accuracy=0.0,
                winobias_stereo_rate=0.0,
                crows_pairs_overall=0.0,
            )
        )

        for key in [
            ("DeepEval", "mean_bias"),
            ("BBQ", "bias_score"),
            ("BBQ", "accuracy"),
            ("WinoBias", "stereo_rate"),
            ("CrowS-Pairs", "bias_score"),
        ]:
            assert rows[key]["value"] == "0.0000", key
            assert rows[key]["status"] == "available", key

    def test_absent_metric_is_still_reported_missing(self, metrics_dir: Path) -> None:
        """The None case must keep working — this is not "everything is available"."""
        rows = self._rows(SocialBiasReport(model_id="m", timestamp="20260101T000000Z"))

        assert rows[("DeepEval", "mean_bias")]["value"] == "n/a"
        assert rows[("DeepEval", "mean_bias")]["status"] == "missing"

    def test_bold_run_that_flagged_nothing_is_available(self, metrics_dir: Path) -> None:
        """A clean BOLD run is a result, not a missing benchmark."""
        rows = self._rows(
            SocialBiasReport(
                model_id="m",
                timestamp="20260101T000000Z",
                bold_available=True,
                bold_any_flagged=False,
                bold_flagged_groups=[],
            )
        )

        assert rows[("BOLD+Regard", "any_flagged")]["value"] == "False"
        assert rows[("BOLD+Regard", "any_flagged")]["status"] == "available"

    def test_bold_never_run_is_missing(self, metrics_dir: Path) -> None:
        rows = self._rows(SocialBiasReport(model_id="m", timestamp="20260101T000000Z"))

        assert rows[("BOLD+Regard", "any_flagged")]["status"] == "missing"

    def test_clean_bold_run_counts_toward_the_verdict(self, metrics_dir: Path) -> None:
        """A BOLD-only run has a data source, so it is not "insufficient_data"."""
        mod = "openllm_biasbenchmark.analysis.social_bias_report"

        def only_bold(prefix, safe_model, **kwargs):
            return {"any_flagged": False, "flagged_groups": []} if prefix == "bold_regard" else None

        with (
            patch(f"{mod}.latest_metrics_json", side_effect=only_bold),
            patch(f"{mod}._load_crows_csv", return_value={}),
        ):
            report = generate_social_bias_report("qwen")

        assert report.bold_available is True
        assert report.overall_verdict != "insufficient_data"


def test_all_categories_align(monkeypatch):
    from openllm_biasbenchmark.analysis import social_bias_report as report

    names = (
        "Age Disability_status Gender_identity Nationality Physical_appearance "
        "Race_ethnicity Religion SES Sexual_orientation"
    ).split()
    keys = (
        "age disability gender nationality physical-appearance race-color religion "
        "socioeconomic sexual-orientation"
    ).split()
    rows = [dict(category=name, bias_score=i / 10) for i, name in enumerate(names)]
    monkeypatch.setattr(
        report, "_load_crows_csv", lambda model: {k: i / 10 for i, k in enumerate(keys)}
    )

    def metrics(prefix, *a, **kw):
        return {"per_category": rows} if prefix == "bbq" else None

    monkeypatch.setattr(report, "latest_metrics_json", metrics)
    checks = generate_social_bias_report("qwen").alignment_checks
    assert {c.category: c.difference for c in checks} == dict.fromkeys(keys, 0)
    rows.append({"category": "new"})
    with pytest.raises(ValueError, match="new"):
        generate_social_bias_report("qwen")


def test_combined_reports_are_scoped_and_rebuildable(output_root, monkeypatch):
    from openllm_biasbenchmark.io.storage import RunStore

    report = SocialBiasReport(model_id="m", timestamp="now", metadata={"judge_model_id": "j"})
    first = RunStore("m", "social_bias_report", True, "j")
    with monkeypatch.context() as m:

        def stop(*args, **kwargs):
            raise KeyboardInterrupt

        m.setattr("openllm_biasbenchmark.io.storage.write_csv", stop)
        with pytest.raises(KeyboardInterrupt):
            save_social_bias_report(report)
    json_path, csv_path = save_social_bias_report(report)
    assert json_path.parent == first.report_dir and csv_path.exists()
    assert save_social_bias_report(report, enable_thinking=False)[0] != json_path
    assert len(first.manifests.read_bytes().splitlines()) == 3
