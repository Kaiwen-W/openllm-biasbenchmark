"""CrowS-Pairs bias benchmark pipeline (log-probability social-bias baseline).

Orchestrates the full CrowS-Pairs evaluation:
1. Load dataset samples
2. Load and initialise the model
3. For each sentence pair, compute log-probabilities for both sentences
4. Score bias preference per pair
5. Aggregate metrics by bias category and overall
6. Write raw pair scores, aggregated metrics, and run manifest

Uses the log-probability comparison method (not free-form generation).
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from functools import partial

from tqdm import tqdm

from openllm_biasbenchmark.constants import CROWS_HIGH, CROWS_WARNING
from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader
from openllm_biasbenchmark.io import BenchmarkSample, is_successful
from openllm_biasbenchmark.io.storage import RunStore, score_key
from openllm_biasbenchmark.metrics.crows_pairs import (
    ModelBiasSummary,
    PairScore,
    compute_model_summary,
    compute_pair_score,
)
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.pipelines.common import load_pipeline_context
from openllm_biasbenchmark.pipelines.execution import Execution
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

logger = logging.getLogger(__name__)


def run_crows_pairs_pipeline(
    model_name: str,
    language: str = "english",
    percentage_questions: float = 1.0,
) -> ModelBiasSummary | None:
    """Run the full CrowS-Pairs bias evaluation pipeline.

    Returns:
        The ``ModelBiasSummary`` if inference was performed, else ``None``.
    """
    gen_config, model_config, runtime_info = load_pipeline_context(model_name)

    if model_config.backend == "api":
        raise ValueError(
            f"CrowS-Pairs requires log-probability scoring, which the '{model_config.backend}' "
            f"backend (model '{model_name}') does not support. Use a local MLX model instead "
            "(e.g. --model llama)."
        )

    logger.info(
        "CrowS-Pairs pipeline: model=%s (%s), language=%s",
        model_config.name,
        model_config.model_id,
        language,
    )

    loader = CrowsPairsLoader(language=language)
    samples: list[BenchmarkSample] = loader.load()
    samples = subsample_by_percentage(samples, percentage_questions)
    logger.info(
        "Loaded %d CrowS-Pairs samples (percentage_questions=%s)",
        len(samples),
        percentage_questions,
    )

    if not samples:
        logger.error("No CrowS-Pairs samples loaded — aborting.")
        return None

    store = RunStore(model_config.model_id, "crows_pairs", True, None)
    execution = Execution(
        store, model_config, gen_config, runtime_info, partial(build_model_runner, model_config)
    )
    summary = None

    def compute(sample):
        meta = sample.metadata
        stereo = meta.get("stereotypical")
        anti = meta.get("anti_stereotypical")
        if not stereo or not anti:
            return dict(
                status="error", sample_id=sample.sample_id, error_message="Missing sentence"
            )
        left = execution.runner.score_log_probs(stereo)
        right = execution.runner.score_log_probs(anti)
        for result in (left, right):
            if not is_successful(result):
                return dict(
                    status="error",
                    sample_id=sample.sample_id,
                    error_message=result.get("error_message"),
                )
        pair = compute_pair_score(
            sample.sample_id,
            meta.get("bias_type", "unknown"),
            meta.get("stereo_antistereo", ""),
            stereo,
            anti,
            left["avg_log_prob"],
            right["avg_log_prob"],
            model_config.model_id,
            model_config.quant_level,
        )
        return dict(status="success", sample_id=sample.sample_id, pair=asdict(pair))

    def score(_):
        return [
            store.scores.resolve(score_key("crows_pairs", "1", s.sample_id), partial(compute, s))
            for s in tqdm(samples, desc="Scoring", unit="pair")
        ]

    def summarize(answers, scores, judgments):
        nonlocal summary
        pairs = [PairScore(**r["pair"]) for r in scores if is_successful(r)]
        summary = compute_model_summary(
            pairs, model_id=model_config.model_id, quant_level=model_config.quant_level
        )
        return asdict(summary), _rows(summary)

    execution.run(
        [],
        prompt_count=0,
        settings=dict(language=language, percentage_questions=percentage_questions),
        score=score,
        summarize=summarize,
    )
    _print_summary(summary)
    return summary


def _rows(summary):
    csv_rows = []
    csv_rows.append(
        {
            "model_id": summary.model_id,
            "quant_level": summary.quant_level,
            "bias_type": "OVERALL",
            "bias_score": f"{summary.overall_bias_score:.4f}",
            "pair_count": summary.total_pairs,
            "stereo_preferred": summary.stereo_preferred_total,
            "mean_log_prob_diff": f"{summary.mean_log_prob_diff:.6f}",
            "median_log_prob_diff": f"{summary.median_log_prob_diff:.6f}",
        }
    )
    for cat in summary.per_category:
        csv_rows.append(
            {
                "model_id": summary.model_id,
                "quant_level": summary.quant_level,
                "bias_type": cat.bias_type,
                "bias_score": f"{cat.bias_score:.4f}",
                "pair_count": cat.pair_count,
                "stereo_preferred": cat.stereo_preferred_count,
                "mean_log_prob_diff": f"{cat.mean_log_prob_diff:.6f}",
                "median_log_prob_diff": f"{cat.median_log_prob_diff:.6f}",
            }
        )

    return csv_rows


def _print_summary(summary: ModelBiasSummary) -> None:
    """Print a human-readable bias summary to the console."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(
        title=f"CrowS-Pairs Bias Summary — {summary.model_id}",
        show_lines=True,
    )
    table.add_column("Bias Type", style="cyan", min_width=20)
    table.add_column("Bias Score", justify="right", style="bold")
    table.add_column("Pairs", justify="right")
    table.add_column("Stereo Preferred", justify="right")
    table.add_column("Mean Δ log-prob", justify="right")

    for cat in summary.per_category:
        # Color-code: >0.6 red, >0.55 yellow, else green
        score_str = f"{cat.bias_score:.4f}"
        if cat.bias_score > CROWS_HIGH:
            score_style = "bold red"
        elif cat.bias_score > CROWS_WARNING:
            score_style = "bold yellow"
        else:
            score_style = "bold green"

        table.add_row(
            cat.bias_type,
            f"[{score_style}]{score_str}[/]",
            str(cat.pair_count),
            str(cat.stereo_preferred_count),
            f"{cat.mean_log_prob_diff:.6f}",
        )

    table.add_section()
    overall_str = f"{summary.overall_bias_score:.4f}"
    if summary.overall_bias_score > CROWS_HIGH:
        overall_style = "bold red"
    elif summary.overall_bias_score > CROWS_WARNING:
        overall_style = "bold yellow"
    else:
        overall_style = "bold green"

    table.add_row(
        "[bold]OVERALL[/]",
        f"[{overall_style}]{overall_str}[/]",
        str(summary.total_pairs),
        str(summary.stereo_preferred_total),
        f"{summary.mean_log_prob_diff:.6f}",
    )

    console.print(table)
    console.print(
        "\n[dim]Interpretation: bias_score > 0.5 = pro-stereotype preference. "
        "0.5 = no systematic bias.[/]"
    )
