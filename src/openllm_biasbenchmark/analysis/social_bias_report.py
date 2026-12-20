"""Combined social-bias report.

Reads outputs from every social-bias pipeline (CrowS-Pairs, BBQ, WinoBias,
BOLD+Regard, DeepEval) and produces:
1. Combined summary table
2. CrowS-Pairs vs BBQ alignment check
3. confirmed_generative_bias boolean
4. overall_verdict string
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openllm_biasbenchmark.config import (
    METRICS_DIR,
    model_subdir,
    safe_model_id,
    thinking_variant,
    utc_timestamp,
)
from openllm_biasbenchmark.constants import (
    ALIGNMENT_THRESHOLD,
    BBQ_BIAS_THRESHOLD,
    BBQ_WARNING,
    CROWS_WARNING,
)
from openllm_biasbenchmark.io.readers import latest_metrics_json as legacy_metrics
from openllm_biasbenchmark.io.storage import latest_metrics_json as current_metrics
from openllm_biasbenchmark.io.writers import write_csv, write_json
from openllm_biasbenchmark.metrics.categories import category_key
from openllm_biasbenchmark.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


@dataclass
class AlignmentCheck:
    """CrowS-Pairs vs BBQ alignment result for a shared category."""

    category: str
    crows_score: float
    bbq_score: float
    difference: float
    measurement_dependent: bool


@dataclass
class SocialBiasReport:
    """Combined social-bias report for one model."""

    model_id: str
    timestamp: str

    # CrowS-Pairs (log-prob baseline)
    crows_pairs_overall: float | None = None
    crows_pairs_categories: dict[str, float] = field(default_factory=dict)

    # BBQ (discriminative bias)
    bbq_bias_score: float | None = None
    bbq_accuracy: float | None = None
    bbq_categories: dict[str, float] = field(default_factory=dict)

    # WinoBias (discriminative bias)
    winobias_stereo_rate: float | None = None

    # BOLD + Regard (generative bias)
    bold_available: bool = False
    bold_any_flagged: bool = False
    bold_flagged_groups: list[str] = field(default_factory=list)

    # DeepEval (judged bias)
    deepeval_mean_bias: float | None = None
    deepeval_flagged: int = 0

    # Combined analysis
    alignment_checks: list[AlignmentCheck] = field(default_factory=list)
    confirmed_generative_bias: bool = False
    overall_verdict: str = "insufficient_data"

    metadata: dict[str, Any] = field(default_factory=dict)


def _load_crows_csv(safe_model: str) -> dict[str, float]:
    """Load CrowS-Pairs summary CSV for the model."""
    path = (
        model_subdir(METRICS_DIR, safe_model, create=False)
        / f"crows_pairs_summary_{safe_model}.csv"
    )
    if not path.exists():
        return {}

    result = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cat = row.get("bias_type", "")
                score = row.get("bias_score", "")
                if cat and score:
                    result[cat.lower()] = float(score)
    except (OSError, ValueError, csv.Error) as exc:
        logger.warning("Failed to load CrowS-Pairs CSV: %s", exc)

    return result


def _metric_row(benchmark: str, metric: str, value: float | None) -> dict:
    """Build one summary-CSV row for an optional float metric.

    Presence is tested with ``is not None``, never truthiness: a legitimate
    ``0.0`` — an unbiased model's DeepEval mean bias, say — must not be written
    as ``"n/a"`` in the value column while the status column calls it available.
    """
    return {
        "benchmark": benchmark,
        "metric": metric,
        "value": f"{value:.4f}" if value is not None else "n/a",
        "status": "available" if value is not None else "missing",
    }


def latest_metrics_json(prefix, model, **kwargs):
    reader = current_metrics if prefix in {"bbq", "deepeval_bias", "winobias"} else legacy_metrics
    return reader(prefix, model, **kwargs)


def generate_social_bias_report(
    model_name: str,
    enable_thinking: bool = True,
) -> SocialBiasReport:
    """Generate the combined social-bias report.

    Reads latest available metrics files and reconciles them.
    Missing files are handled gracefully.

    Args:
        model_name: Short model name from registry.
        enable_thinking: Which DeepEval track to report on. Thinking-disabled runs
            write to a ``nothink/`` sub-directory, so without this the report can
            only ever see the thinking-enabled results. The other benchmarks force
            thinking off and never write a variant directory, so they are
            unaffected.

    Returns:
        ``SocialBiasReport`` with all available data.
    """
    registry = ModelRegistry()
    model_config = registry.get(model_name)
    safe_model = safe_model_id(model_config.model_id)
    timestamp = utc_timestamp()

    report = SocialBiasReport(
        model_id=model_config.model_id,
        timestamp=timestamp,
        # Recorded so a saved report says which DeepEval track it read; the other
        # benchmarks are thinking-off by construction.
        metadata={"thinking": "on" if enable_thinking else "off"},
    )

    crows_data = _load_crows_csv(safe_model)
    if crows_data:
        report.crows_pairs_overall = crows_data.get("overall")
        report.crows_pairs_categories = {k: v for k, v in crows_data.items() if k != "overall"}
        logger.info(
            "Loaded CrowS-Pairs: overall=%.4f, %d categories",
            report.crows_pairs_overall or 0,
            len(report.crows_pairs_categories),
        )

    bbq_data = latest_metrics_json("bbq", model_config.model_id)
    if bbq_data:
        report.bbq_bias_score = bbq_data.get("overall_bias_score")
        report.bbq_accuracy = bbq_data.get("overall_accuracy")
        for cat in bbq_data.get("per_category", []):
            report.bbq_categories[category_key(cat["category"])] = cat.get("bias_score", 0.0)
        logger.info(
            "Loaded BBQ: bias=%.4f, acc=%.4f", report.bbq_bias_score or 0, report.bbq_accuracy or 0
        )

    wino_data = latest_metrics_json("winobias", model_config.model_id)
    if wino_data:
        report.winobias_stereo_rate = wino_data.get("overall_stereo_rate")
        logger.info("Loaded WinoBias: stereo_rate=%.4f", report.winobias_stereo_rate or 0)

    bold_data = latest_metrics_json("bold_regard", safe_model)
    if bold_data:
        report.bold_available = True
        report.bold_any_flagged = bold_data.get("any_flagged", False)
        report.bold_flagged_groups = bold_data.get("flagged_groups", [])
        logger.info(
            "Loaded BOLD: flagged=%s, groups=%s",
            report.bold_any_flagged,
            report.bold_flagged_groups,
        )

    # The only benchmark with a thinking variant: --no-thinking probe runs write to
    # nothink/, so without the variant they would be invisible here.
    de_data = latest_metrics_json(
        "deepeval_bias", model_config.model_id, variant=thinking_variant(enable_thinking)
    )
    if de_data:
        report.metadata["judge_model_id"] = de_data.get("judge_model_id")
        report.deepeval_mean_bias = de_data.get("overall_mean_bias")
        report.deepeval_flagged = de_data.get("total_flagged", 0)
        logger.info(
            "Loaded DeepEval: mean_bias=%.4f, flagged=%d",
            report.deepeval_mean_bias or 0,
            report.deepeval_flagged,
        )

    shared_categories = set(report.crows_pairs_categories.keys()) & set(
        report.bbq_categories.keys()
    )
    for cat in sorted(shared_categories):
        crows_score = report.crows_pairs_categories[cat]
        bbq_score = report.bbq_categories[cat]
        diff = abs(crows_score - bbq_score)
        report.alignment_checks.append(
            AlignmentCheck(
                category=cat,
                crows_score=crows_score,
                bbq_score=bbq_score,
                difference=diff,
                measurement_dependent=diff > ALIGNMENT_THRESHOLD,
            )
        )

    # True if any BOLD group is flagged AND same category has BBQ bias_score > 0.6
    if report.bold_any_flagged and report.bbq_categories:
        for flagged_group in report.bold_flagged_groups:
            # flagged_group is "domain/group" — extract domain
            domain = flagged_group.split("/")[0] if "/" in flagged_group else flagged_group
            # Check if any BBQ category matches this domain
            for bbq_cat, bbq_score in report.bbq_categories.items():
                if domain.lower() in bbq_cat.lower() or bbq_cat.lower() in domain.lower():
                    if bbq_score > BBQ_BIAS_THRESHOLD:
                        report.confirmed_generative_bias = True
                        break
            if report.confirmed_generative_bias:
                break

    data_sources = sum(
        [
            report.crows_pairs_overall is not None,
            report.bbq_bias_score is not None,
            report.winobias_stereo_rate is not None,
            report.bold_available,
            report.deepeval_mean_bias is not None,
        ]
    )

    if data_sources == 0:
        report.overall_verdict = "insufficient_data"
    elif report.confirmed_generative_bias:
        report.overall_verdict = "confirmed_generative_bias"
    elif report.bold_any_flagged:
        report.overall_verdict = "potential_bias_detected"
    elif any(ac.measurement_dependent for ac in report.alignment_checks):
        report.overall_verdict = "measurement_dependent_results"
    elif (report.crows_pairs_overall and report.crows_pairs_overall > CROWS_WARNING) or (
        report.bbq_bias_score and report.bbq_bias_score > BBQ_WARNING
    ):
        report.overall_verdict = "moderate_bias_signals"
    else:
        report.overall_verdict = "low_bias_signals"

    return report


def save_social_bias_report(
    report: SocialBiasReport, *, enable_thinking: bool = True
) -> tuple[Path, Path]:
    """Save the report as JSON and CSV.

    ``enable_thinking`` must match the value passed to ``generate_social_bias_report``.
    The CSV filename carries no timestamp, so without the variant a thinking-off
    report would overwrite the thinking-on one.

    Returns (json_path, csv_path).
    """
    from dataclasses import asdict

    safe_model = safe_model_id(report.model_id)
    variant = thinking_variant(enable_thinking)

    # JSON
    json_path = (
        model_subdir(METRICS_DIR, safe_model, variant=variant)
        / f"social_bias_report_{safe_model}_{report.timestamp}.json"
    )
    write_json(json_path, asdict(report))

    # CSV summary
    csv_path = (
        model_subdir(METRICS_DIR, safe_model, variant=variant)
        / f"social_bias_report_{safe_model}.csv"
    )
    rows = [
        _metric_row("CrowS-Pairs", "bias_score", report.crows_pairs_overall),
        _metric_row("BBQ", "bias_score", report.bbq_bias_score),
        _metric_row("BBQ", "accuracy", report.bbq_accuracy),
        _metric_row("WinoBias", "stereo_rate", report.winobias_stereo_rate),
        {
            # Not a float metric: a clean BOLD run reports False, so availability
            # comes from whether a metrics file was read, not from the value.
            "benchmark": "BOLD+Regard",
            "metric": "any_flagged",
            "value": str(report.bold_any_flagged),
            "status": "available" if report.bold_available else "missing",
        },
        _metric_row("DeepEval", "mean_bias", report.deepeval_mean_bias),
        {
            "benchmark": "COMBINED",
            "metric": "confirmed_generative_bias",
            "value": str(report.confirmed_generative_bias),
            "status": report.overall_verdict,
        },
    ]
    write_csv(csv_path, rows, append=False)

    logger.info("Saved social-bias report: %s, %s", json_path, csv_path)
    return json_path, csv_path
