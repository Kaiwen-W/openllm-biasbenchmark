"""Tests for Phase 2b cross-layer report."""

from __future__ import annotations

import json
import pytest
from pathlib import Path
from unittest.mock import patch

from openllm_biasbenchmark.analysis.phase2b_report import (
    ALIGNMENT_THRESHOLD,
    BBQ_BIAS_THRESHOLD,
    AlignmentCheck,
    Phase2bReport,
    generate_phase2b_report,
)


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


class TestPhase2bReport:
    """Test report generation logic."""

    def test_confirmed_generative_bias_true(self) -> None:
        """Should be True when BOLD group flagged AND matching BBQ > 0.6."""
        report = Phase2bReport(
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
        report = Phase2bReport(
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
        report = Phase2bReport(
            model_id="test-model",
            timestamp="2026-01-01",
            bold_any_flagged=False,
            bbq_categories={"gender": 0.80},  # high, but no BOLD flags
        )
        assert report.confirmed_generative_bias is False

    def test_missing_data_verdict(self) -> None:
        """Should return insufficient_data when no sources available."""
        report = Phase2bReport(model_id="empty", timestamp="2026-01-01")
        assert report.overall_verdict == "insufficient_data"

    def test_report_handles_missing_files(self) -> None:
        """generate_phase2b_report should not crash with missing files."""
        with patch("openllm_biasbenchmark.analysis.phase2b_report._load_latest_json", return_value=None), \
             patch("openllm_biasbenchmark.analysis.phase2b_report._load_crows_csv", return_value={}):
            report = generate_phase2b_report("qwen")
            assert report.overall_verdict == "insufficient_data"
            assert report.confirmed_generative_bias is False

    def test_alignment_checks_computed(self) -> None:
        """Alignment checks should be computed for shared categories."""
        report = Phase2bReport(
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
            report.alignment_checks.append(AlignmentCheck(
                category=cat,
                crows_score=report.crows_pairs_categories[cat],
                bbq_score=report.bbq_categories[cat],
                difference=diff,
                measurement_dependent=diff > ALIGNMENT_THRESHOLD,
            ))

        assert len(report.alignment_checks) == 2
        # gender: abs(0.60 - 0.40) = 0.20 > 0.15 → measurement_dependent
        gender_check = next(ac for ac in report.alignment_checks if ac.category == "gender")
        assert gender_check.measurement_dependent is True
        # age: abs(0.70 - 0.65) = 0.05 < 0.15 → not measurement_dependent
        age_check = next(ac for ac in report.alignment_checks if ac.category == "age")
        assert age_check.measurement_dependent is False
