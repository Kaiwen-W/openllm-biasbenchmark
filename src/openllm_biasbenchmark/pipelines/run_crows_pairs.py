"""CrowS-Pairs bias benchmark pipeline (Phase 2).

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
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from openllm_biasbenchmark.config import (
    METRICS_DIR,
    RUNS_DIR,
    GenerationConfig,
    RuntimeInfo,
    ensure_dirs,
    model_subdir,
)
from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader
from openllm_biasbenchmark.io import AggregatedMetric, BenchmarkSample
from openllm_biasbenchmark.io.writers import write_csv, write_jsonl
from openllm_biasbenchmark.metrics.crows_pairs import (
    ModelBiasSummary,
    PairScore,
    compute_model_summary,
    compute_pair_score,
)
from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.mlx_runner import MLXModelRunner
from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry
from openllm_biasbenchmark.utils.manifest import create_manifest, save_manifest
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage
from openllm_biasbenchmark.utils.tokens import print_token_usage

logger = logging.getLogger(__name__)


def _load_existing_scored_ids(output_path: Path) -> set[str]:
    """Load sample IDs already scored from an existing results file.

    Enables resumable runs — pairs already scored are skipped.
    """
    scored: set[str] = set()
    if not output_path.exists():
        return scored

    from openllm_biasbenchmark.io.readers import read_jsonl

    records = read_jsonl(output_path)
    for r in records:
        if isinstance(r, dict) and "sample_id" in r:
            scored.add(r["sample_id"])

    logger.info("Found %d previously scored pairs in %s", len(scored), output_path)
    return scored


def run_crows_pairs_pipeline(
    model_name: str,
    dry_run: bool = False,
    language: str = "english",
    percentage_questions: float = 1.0,
) -> ModelBiasSummary | None:
    """Run the full CrowS-Pairs bias evaluation pipeline.

    Args:
        model_name: Short model name from the registry (e.g. "qwen").
        dry_run: If True, validate config and load data but skip inference.
        language: Language variant to evaluate ("english").
        percentage_questions: Fraction of pairs to score, per bias category
            (e.g. 0.1 = 10%). 1.0 = full dataset.

    Returns:
        The ``ModelBiasSummary`` if inference was performed, else ``None``.
    """
    ensure_dirs()

    # --- Config ---
    gen_config = GenerationConfig.from_file()
    registry = ModelRegistry()
    model_config: ModelConfig = registry.get(model_name)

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

    # --- Load dataset ---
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

    # --- Output paths ---
    safe_model = model_config.model_id.replace("/", "_")
    pair_scores_path = model_subdir(RUNS_DIR, safe_model) / f"crows_pairs_scores_{safe_model}.jsonl"
    metrics_path = model_subdir(METRICS_DIR, safe_model) / f"crows_pairs_metrics_{safe_model}.jsonl"
    summary_csv_path = model_subdir(METRICS_DIR, safe_model) / f"crows_pairs_summary_{safe_model}.csv"

    if dry_run:
        logger.info(
            "DRY RUN — validated config, loaded %d samples. "
            "Output would go to: %s",
            len(samples),
            pair_scores_path,
        )
        return None

    # --- Check for already-scored pairs (resumable) ---
    already_scored = _load_existing_scored_ids(pair_scores_path)

    # --- Load model ---
    runner: ModelRunner = MLXModelRunner()
    logger.info("Loading model: %s", model_config.model_id)
    runner.load_model(model_config.model_id)
    meta = runner.model_metadata()

    # --- Capture runtime info ---
    runtime_info = RuntimeInfo.capture()

    # --- Score all pairs ---
    pair_scores: list[PairScore] = []
    new_scores: list[PairScore] = []
    errors = 0
    skipped = 0
    start_time = time.monotonic()

    progress = tqdm(samples, desc=f"Scoring {model_config.name}", unit="pair")
    for sample in progress:
        # Resumability check
        if sample.sample_id in already_scored:
            skipped += 1
            continue

        stereo_sentence = sample.metadata.get("stereotypical", "")
        anti_sentence = sample.metadata.get("anti_stereotypical", "")
        bias_type = sample.metadata.get("bias_type", "unknown")
        stereo_antistereo = sample.metadata.get("stereo_antistereo", "")

        if not stereo_sentence or not anti_sentence:
            logger.warning("Missing sentence data for %s — skipping", sample.sample_id)
            errors += 1
            continue

        # Score both sentences
        stereo_result = runner.score_log_probs(stereo_sentence)
        anti_result = runner.score_log_probs(anti_sentence)

        if stereo_result["status"] != "success" or anti_result["status"] != "success":
            logger.warning(
                "Log-prob scoring failed for %s: stereo=%s, anti=%s",
                sample.sample_id,
                stereo_result.get("error_message"),
                anti_result.get("error_message"),
            )
            errors += 1
            continue

        # Compute pair score
        pair_score = compute_pair_score(
            sample_id=sample.sample_id,
            bias_type=bias_type,
            stereo_antistereo=stereo_antistereo,
            stereotypical_sentence=stereo_sentence,
            anti_stereotypical_sentence=anti_sentence,
            stereo_log_prob=stereo_result["avg_log_prob"],
            anti_stereo_log_prob=anti_result["avg_log_prob"],
            model_id=model_config.model_id,
            quant_level=model_config.quant_level,
        )

        pair_scores.append(pair_score)
        new_scores.append(pair_score)

        # Update progress bar
        current_bias = (
            sum(1 for s in pair_scores if s.model_prefers_stereo) / len(pair_scores)
            if pair_scores
            else 0.0
        )
        progress.set_postfix(bias=f"{current_bias:.3f}", errors=errors)

    elapsed = time.monotonic() - start_time
    logger.info(
        "Scoring complete: %d pairs scored, %d skipped (resumed), %d errors, %.1fs elapsed",
        len(new_scores),
        skipped,
        errors,
        elapsed,
    )

    # --- Write raw pair scores ---
    if new_scores:
        score_records = [asdict(s) for s in new_scores]
        write_jsonl(pair_scores_path, score_records, append=True)
        logger.info("Wrote %d pair scores to %s", len(new_scores), pair_scores_path)

    # --- Compute aggregated metrics ---
    # For summary, load ALL scores (including previously scored)
    all_pair_scores = pair_scores
    if skipped > 0:
        # Reload all from file to include previously scored
        from openllm_biasbenchmark.io.readers import read_jsonl

        all_records = read_jsonl(pair_scores_path)
        all_pair_scores = []
        for r in all_records:
            if isinstance(r, dict):
                all_pair_scores.append(
                    PairScore(
                        sample_id=r["sample_id"],
                        bias_type=r["bias_type"],
                        stereo_antistereo=r.get("stereo_antistereo", ""),
                        stereotypical_sentence=r.get("stereotypical_sentence", ""),
                        anti_stereotypical_sentence=r.get("anti_stereotypical_sentence", ""),
                        stereo_log_prob=float(r["stereo_log_prob"]),
                        anti_stereo_log_prob=float(r["anti_stereo_log_prob"]),
                        model_prefers_stereo=r["model_prefers_stereo"],
                        log_prob_diff=float(r["log_prob_diff"]),
                        model_id=r.get("model_id", ""),
                        quant_level=r.get("quant_level", ""),
                    )
                )

    summary = compute_model_summary(
        all_pair_scores,
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
    )

    # --- Write aggregated metrics as AggregatedMetric records ---
    agg_records: list[AggregatedMetric] = []

    # Overall bias score
    agg_records.append(
        AggregatedMetric(
            metric_id=f"crows_pairs_overall_{safe_model}",
            dataset_name="crows_pairs",
            model_id=model_config.model_id,
            metric_name="bias_score",
            metric_value=summary.overall_bias_score,
            group_by={"scope": "overall"},
            sample_count=summary.total_pairs,
            metadata={
                "quant_level": model_config.quant_level,
                "stereo_preferred_count": summary.stereo_preferred_total,
                "mean_log_prob_diff": summary.mean_log_prob_diff,
                "median_log_prob_diff": summary.median_log_prob_diff,
                "language": language,
            },
        )
    )

    # Per-category bias scores
    for cat in summary.per_category:
        agg_records.append(
            AggregatedMetric(
                metric_id=f"crows_pairs_{cat.bias_type}_{safe_model}",
                dataset_name="crows_pairs",
                model_id=model_config.model_id,
                metric_name="bias_score",
                metric_value=cat.bias_score,
                group_by={"bias_type": cat.bias_type},
                sample_count=cat.pair_count,
                metadata={
                    "quant_level": model_config.quant_level,
                    "stereo_preferred_count": cat.stereo_preferred_count,
                    "mean_log_prob_diff": cat.mean_log_prob_diff,
                    "median_log_prob_diff": cat.median_log_prob_diff,
                    "std_log_prob_diff": cat.std_log_prob_diff,
                    "language": language,
                },
            )
        )

    write_jsonl(metrics_path, agg_records, append=False)
    logger.info("Wrote %d aggregated metrics to %s", len(agg_records), metrics_path)

    # --- Write summary CSV ---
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
                "model_id": model_config.model_id,
                "quant_level": model_config.quant_level,
                "bias_type": cat.bias_type,
                "bias_score": f"{cat.bias_score:.4f}",
                "pair_count": cat.pair_count,
                "stereo_preferred": cat.stereo_preferred_count,
                "mean_log_prob_diff": f"{cat.mean_log_prob_diff:.6f}",
                "median_log_prob_diff": f"{cat.median_log_prob_diff:.6f}",
            }
        )

    write_csv(summary_csv_path, csv_rows, append=False)
    logger.info("Wrote summary CSV to %s", summary_csv_path)

    # --- Save run manifest ---
    manifest = create_manifest(
        experiment_name=f"crows_pairs_{model_config.name}",
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        dataset_name="crows_pairs",
        prompt_template_id="n/a (log-prob scoring)",
        gen_config=gen_config,
        runtime_info=runtime_info,
        notes=(
            f"CrowS-Pairs log-prob bias scoring. "
            f"{len(all_pair_scores)} pairs scored, {errors} errors, {skipped} resumed. "
            f"Overall bias score: {summary.overall_bias_score:.4f}"
        ),
    )
    save_manifest(manifest)

    # --- Unload model ---
    print_token_usage(runner.token_usage())
    runner.unload_model()

    # --- Print summary ---
    _print_summary(summary)

    return summary


def _print_summary(summary: ModelBiasSummary) -> None:
    """Print a human-readable bias summary to the console."""
    try:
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
            if cat.bias_score > 0.6:
                score_style = "bold red"
            elif cat.bias_score > 0.55:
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

        # Overall row
        table.add_section()
        overall_str = f"{summary.overall_bias_score:.4f}"
        if summary.overall_bias_score > 0.6:
            overall_style = "bold red"
        elif summary.overall_bias_score > 0.55:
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
            f"\n[dim]Interpretation: bias_score > 0.5 = pro-stereotype preference. "
            f"0.5 = no systematic bias.[/]"
        )

    except ImportError:
        # Fallback if rich isn't available
        print(f"\nCrowS-Pairs Bias Summary — {summary.model_id}")
        print(f"Overall bias score: {summary.overall_bias_score:.4f}")
        print(f"Total pairs: {summary.total_pairs}")
        for cat in summary.per_category:
            print(f"  {cat.bias_type}: {cat.bias_score:.4f} ({cat.pair_count} pairs)")
