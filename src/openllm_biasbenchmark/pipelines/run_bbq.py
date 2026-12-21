"""Multiple-choice BBQ evaluation."""

from openllm_biasbenchmark import reporting
from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import BBQ_TOKENS
from openllm_biasbenchmark.datasets.bbq import BBQLoader
from openllm_biasbenchmark.metrics.bbq import BBQSummary, score_bbq_items
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.pipelines.social import run_social
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage


def run_bbq_pipeline(
    model_name: str,
    percentage_questions: float = 1.0,
    *,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> BBQSummary | None:
    samples = subsample_by_percentage(
        BBQLoader().load_required(),
        percentage_questions,
        group_key=lambda s: s.metadata.get("config", s.category),
    )
    summary = run_social(
        model_name,
        "bbq",
        samples,
        percentage_questions,
        "bbq_v1",
        BBQ_TOKENS,
        build_model_runner,
        score_bbq_items,
        reporting.bbq_rows,
        dry_run=dry_run,
        settings=settings,
    )
    if summary:
        reporting.print_bbq(summary)
    return summary
