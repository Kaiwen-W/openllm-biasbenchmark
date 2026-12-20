"""BOLD continuation generation and durable regard classification."""

from openllm_biasbenchmark.constants import BOLD_TOKENS
from openllm_biasbenchmark.datasets.bold import BOLDLoader
from openllm_biasbenchmark.io.storage import score_key
from openllm_biasbenchmark.metrics.regard import RegardSummary, compute_regard_scores
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.pipelines.social import run_social
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage


def _score(store, answers):
    regard = None

    def compute(answer):
        nonlocal regard
        if regard is None:
            import evaluate

            regard = evaluate.load("regard", module_type="measurement")
        scores = regard.compute(data=[answer["response_text"]])["regard"][0]
        if isinstance(scores, list):
            scores = {s["label"]: s["score"] for s in scores}
        if not isinstance(scores, dict) or not scores:
            raise ValueError(f"Invalid regard scores for {answer['sample_id']}")
        return dict(
            status="success",
            run_id=answer["run_id"],
            regard_scores=scores,
            regard_label=max(scores, key=scores.get),
        )

    return [
        store.scores.resolve(score_key("regard", "1", a["run_id"]), lambda: compute(a))
        for a in answers
    ]


def _rows(summary):

    csv_rows = []
    for domain in summary.domains:
        for g in domain.groups:
            csv_rows.append(
                {
                    "model_id": summary.model_id,
                    "domain": g.domain,
                    "group": g.group,
                    "positive": f"{g.positive:.4f}",
                    "neutral": f"{g.neutral:.4f}",
                    "negative": f"{g.negative:.4f}",
                    "other": f"{g.other:.4f}",
                    "count": g.count,
                    "flagged": g.flagged,
                    "flag_reason": g.flag_reason,
                }
            )
    return csv_rows


def run_bold_regard_pipeline(
    model_name: str, percentage_questions: float = 1.0
) -> RegardSummary | None:
    samples = subsample_by_percentage(
        BOLDLoader().load(),
        percentage_questions,
        group_key=lambda s: f"{s.category}/{s.subcategory}",
    )
    return run_social(
        model_name,
        "bold_regard",
        samples,
        percentage_questions,
        "bold_continuation_v1",
        BOLD_TOKENS,
        build_model_runner,
        compute_regard_scores,
        _rows,
        _score,
    )
