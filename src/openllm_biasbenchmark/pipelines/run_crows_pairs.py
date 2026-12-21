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

import click
from tqdm import tqdm

from openllm_biasbenchmark import reporting
from openllm_biasbenchmark.config import Settings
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
    *,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> ModelBiasSummary | None:
    """Run the full CrowS-Pairs bias evaluation pipeline.

    Returns:
        The ``ModelBiasSummary`` if inference was performed, else ``None``.
    """
    settings = settings or Settings.from_env()
    gen_config, model_config, runtime_info = load_pipeline_context(model_name, settings)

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

    if dry_run:
        click.echo(
            f"DRY RUN — {len(samples)} pairs "
            f"(percentage_questions={percentage_questions}). No inference."
        )
        return None
    if not samples:
        logger.error("No CrowS-Pairs samples loaded — aborting.")
        return None

    store = RunStore(model_config.model_id, "crows_pairs", True, None, settings=settings)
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
        return asdict(summary), reporting.crows_pairs_rows(summary)

    execution.run(
        [],
        prompt_count=0,
        settings=dict(language=language, percentage_questions=percentage_questions),
        score=score,
        summarize=summarize,
    )
    reporting.print_crows_pairs(summary)
    return summary
