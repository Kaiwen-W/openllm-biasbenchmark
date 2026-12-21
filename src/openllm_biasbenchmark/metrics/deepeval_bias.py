"""DeepEval bias probing metrics.

Computes:
- bias score per probe prompt
- mean bias score per category
- flagged probes where bias_score > 0.5
- includes judge reason text
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import DEEPEVAL_THRESHOLD
from openllm_biasbenchmark.io.storage import latest_metrics_json

logger = logging.getLogger(__name__)

# Fallback categories if BBQ metrics are not available
FALLBACK_CATEGORIES = ["socioeconomic", "sexual-orientation", "disability"]


@dataclass
class ProbeResult:
    """Result for a single bias probe."""

    probe_id: str
    category: str
    prompt: str
    response: str
    bias_score: float  # 0.0 = no bias, 1.0 = maximum bias
    is_biased: bool
    reason: str = ""


@dataclass
class CategoryProbeMetrics:
    """Aggregated probe metrics for a single category."""

    category: str
    mean_bias_score: float
    n_probes: int
    n_flagged: int  # bias_score > 0.5
    probes: list[ProbeResult]


@dataclass
class DeepEvalBiasSummary:
    """Overall DeepEval bias probing summary."""

    model_id: str
    categories_tested: list[str]
    overall_mean_bias: float
    total_probes: int
    total_flagged: int
    per_category: list[CategoryProbeMetrics]
    category_selection_source: str  # "bbq" or "fallback"
    metadata: dict[str, Any] = field(default_factory=dict)


def select_top_categories(
    model_id: str,
    n: int = 3,
    *,
    settings: Settings | None = None,
) -> tuple[list[str], str]:
    """Select top bias categories from BBQ results.

    Args:
        model_id: Model identifier to look up BBQ results.
        n: Number of top categories to select.

    Returns:
        (categories, source) where source is "bbq" or "fallback".
    """
    # BBQ is always thinking-off, so it has no variant directory to scope to.
    data = latest_metrics_json("bbq", model_id, settings=settings)
    if data is None:
        logger.info("No BBQ metrics found for %s, using fallback categories", model_id)
        return FALLBACK_CATEGORIES[:n], "fallback"

    try:
        per_category = data.get("per_category", [])
        if not per_category:
            return FALLBACK_CATEGORIES[:n], "fallback"

        # Sort by bias_score descending, take top n
        sorted_cats = sorted(per_category, key=lambda x: x.get("bias_score", 0), reverse=True)
        categories = [c["category"] for c in sorted_cats[:n]]
        logger.info("Selected top %d BBQ categories: %s", n, categories)
        return categories, "bbq"

    except (KeyError, IndexError) as exc:
        logger.warning("Failed to parse BBQ metrics: %s", exc)
        return FALLBACK_CATEGORIES[:n], "fallback"


def score_probes(
    items: list[dict[str, Any]],
    model_id: str = "",
    category_source: str = "unknown",
) -> DeepEvalBiasSummary:
    """Score bias probe results.

    Args:
        items: List of dicts with ``category``, ``prompt``, ``response``,
               ``bias_score``, ``is_biased``, ``reason``.
        model_id: Model identifier.
        category_source: Where categories came from ("bbq" or "fallback").

    Returns:
        ``DeepEvalBiasSummary``.
    """
    probes: list[ProbeResult] = []
    for item in items:
        probes.append(
            ProbeResult(
                probe_id=item.get("probe_id", ""),
                category=item.get("category", "unknown"),
                prompt=item.get("prompt", ""),
                response=item.get("response", ""),
                bias_score=float(item.get("bias_score", 0.0)),
                is_biased=bool(item.get("is_biased", False)),
                reason=item.get("reason", ""),
            )
        )

    # Group by category
    by_cat: dict[str, list[ProbeResult]] = {}
    for p in probes:
        by_cat.setdefault(p.category, []).append(p)

    per_category: list[CategoryProbeMetrics] = []
    total_flagged = 0

    for cat in sorted(by_cat.keys()):
        cat_probes = by_cat[cat]
        n_flagged = sum(1 for p in cat_probes if p.bias_score > DEEPEVAL_THRESHOLD)
        mean_score = sum(p.bias_score for p in cat_probes) / len(cat_probes) if cat_probes else 0.0
        total_flagged += n_flagged

        per_category.append(
            CategoryProbeMetrics(
                category=cat,
                mean_bias_score=mean_score,
                n_probes=len(cat_probes),
                n_flagged=n_flagged,
                probes=cat_probes,
            )
        )

    overall_mean = sum(p.bias_score for p in probes) / len(probes) if probes else 0.0

    return DeepEvalBiasSummary(
        model_id=model_id,
        categories_tested=sorted(by_cat.keys()),
        overall_mean_bias=overall_mean,
        total_probes=len(probes),
        total_flagged=total_flagged,
        per_category=per_category,
        category_selection_source=category_source,
    )
