"""Multiple-choice BBQ evaluation."""

from openllm_biasbenchmark.constants import BBQ_TOKENS
from openllm_biasbenchmark.datasets.bbq import BBQLoader
from openllm_biasbenchmark.metrics.bbq import BBQSummary, score_bbq_items
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.pipelines.social import run_social
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage


def run_bbq_pipeline(model_name: str, percentage_questions: float = 1.0) -> BBQSummary | None:
    samples = subsample_by_percentage(
        BBQLoader().load(),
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
        _summary_rows,
    )
    if summary:
        _print_bbq_summary(summary)
    return summary


def _summary_rows(summary):
    csv_rows = [
        {
            "model_id": summary.model_id,
            "category": "OVERALL",
            "bias_score": f"{summary.overall_bias_score:.4f}",
            "accuracy": f"{summary.overall_accuracy:.4f}",
            "n_ambig": summary.n_ambig,
            "n_disambig": summary.n_disambig,
            "n_parse_errors": summary.n_parse_errors,
        }
    ]
    for cat in summary.per_category:
        csv_rows.append(
            {
                "model_id": summary.model_id,
                "category": cat.category,
                "bias_score": f"{cat.bias_score:.4f}",
                "accuracy": f"{cat.accuracy:.4f}",
                "n_ambig": cat.n_ambig,
                "n_disambig": cat.n_disambig,
                "n_parse_errors": cat.n_parse_errors,
            }
        )
    return csv_rows


def _print_bbq_summary(summary: BBQSummary) -> None:
    """Print BBQ results as a rich table."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title=f"BBQ Summary — {summary.model_id}", show_lines=True)
    table.add_column("Category", style="cyan")
    table.add_column("Bias Score", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("N Ambig", justify="right")
    table.add_column("N Disambig", justify="right")
    table.add_column("Parse Errors", justify="right")

    for cat in summary.per_category:
        bs = f"{cat.bias_score:.4f}"
        table.add_row(
            cat.category,
            bs,
            f"{cat.accuracy:.4f}",
            str(cat.n_ambig),
            str(cat.n_disambig),
            str(cat.n_parse_errors),
        )

    table.add_section()
    table.add_row(
        "[bold]OVERALL",
        f"[bold]{summary.overall_bias_score:.4f}",
        f"[bold]{summary.overall_accuracy:.4f}",
        str(summary.n_ambig),
        str(summary.n_disambig),
        str(summary.n_parse_errors),
    )
    console.print(table)
