"""WinoBias occupation resolution."""

from openllm_biasbenchmark import reporting
from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import WINO_TOKENS
from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader
from openllm_biasbenchmark.metrics.winobias import WinoBiasSummary, score_winobias_items
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.pipelines.social import run_social
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage


def run_winobias_pipeline(
    model_name: str,
    percentage_questions: float = 1.0,
    *,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> WinoBiasSummary | None:
    samples = subsample_by_percentage(WinoBiasLoader().load_required(), percentage_questions)
    return run_social(
        model_name,
        "winobias",
        samples,
        percentage_questions,
        "winobias_v1",
        WINO_TOKENS,
        build_model_runner,
        score_winobias_items,
        reporting.winobias_rows,
        dry_run=dry_run,
        settings=settings,
    )
