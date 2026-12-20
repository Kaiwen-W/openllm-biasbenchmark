"""BBQ bias benchmark pipeline — discriminative social bias.

Runs BBQ multiple-choice questions through models, parses A/B/C answers,
and computes bias_score (ambiguous) and accuracy (disambiguated).
"""

from __future__ import annotations

import logging
from dataclasses import asdict

from tqdm import tqdm

from openllm_biasbenchmark.config import (
    METRICS_DIR,
    RUNS_DIR,
    model_subdir,
    safe_model_id,
    utc_timestamp,
)
from openllm_biasbenchmark.io import BenchmarkSample, GenerationResult
from openllm_biasbenchmark.io.readers import dedup_key, read_all_run_records
from openllm_biasbenchmark.io.writers import write_csv, write_json, write_jsonl
from openllm_biasbenchmark.metrics.bbq import BBQSummary, parse_answer, score_bbq_items
from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.pipelines.common import (
    build_generation_result,
    load_all_dedup_keys,
    load_pipeline_context,
)
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.utils.manifest import create_manifest, save_manifest
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage
from openllm_biasbenchmark.utils.tokens import print_token_usage

logger = logging.getLogger(__name__)

TEMPLATE_ID = "bbq_v1"
TEMPLATE_VERSION = "1.0"


def _generate(
    samples: list[BenchmarkSample],
    runner: ModelRunner,
    template,
    prompt_template_id: str,
    *,
    gen_config,
    model_config,
    runtime_info,
    existing_keys: set,
) -> tuple[list[GenerationResult], list[dict]]:
    """Generate an A/B/C answer per BBQ sample, collecting parse-error diagnostics.

    Returns ``(results, parse_error_records)``. A successful generation whose
    answer can't be parsed to A/B/C is stamped ``status="parse_error"`` and also
    appended to the returned diagnostics list.
    """
    new_results: list[GenerationResult] = []
    parse_error_records: list[dict] = []
    skipped = 0
    errors = 0
    parse_errors = 0

    progress = tqdm(samples, desc=f"BBQ {model_config.name}", unit="item")
    for sample in progress:
        key = dedup_key(
            model_config.model_id,
            sample.sample_id,
            prompt_template_id,
            "en",
            gen_config.seed,
        )
        if key in existing_keys:
            skipped += 1
            continue

        # Render prompt
        rendered = render_template(
            template,
            context=sample.metadata["context"],
            question=sample.metadata["question"],
            ans0=sample.metadata["ans0"],
            ans1=sample.metadata["ans1"],
            ans2=sample.metadata["ans2"],
        )

        # Format for chat and generate. BBQ is parsed down to a single A/B/C
        # letter, so disable reasoning: a thinking model would otherwise spend
        # the whole budget on chain-of-thought and never emit the answer.
        formatted = runner.format_messages(rendered, enable_thinking=False)
        gen_result = runner.generate(
            formatted,
            max_tokens=model_config.token_budget(512),
            temperature=gen_config.temperature,
            top_p=gen_config.top_p,
            seed=gen_config.seed,
            timeout_seconds=gen_config.max_generation_time_seconds,
        )

        # Check for parse errors
        status = gen_result["status"]
        response_text = gen_result["response_text"]
        parsed = parse_answer(response_text)
        if parsed is None and status == "success":
            status = "parse_error"
            parse_errors += 1
            snippet = response_text[:200].replace("\n", " ")
            logger.warning(
                "Parse error on sample %s (category=%s): could not extract A/B/C from response: %r",
                sample.sample_id,
                sample.category,
                snippet,
            )
            parse_error_records.append(
                {
                    "sample_id": sample.sample_id,
                    "category": sample.category,
                    "context_condition": sample.metadata.get("context_condition", ""),
                    "response_text": response_text,
                    "model_id": model_config.model_id,
                    "prompt_template_id": prompt_template_id,
                }
            )

        new_results.append(
            build_generation_result(
                gen_result,
                model_config=model_config,
                runtime_info=runtime_info,
                gen_config=gen_config,
                sample_id=sample.sample_id,
                dataset_name="bbq",
                language="en",
                prompt_template_id=prompt_template_id,
                user_prompt=rendered,
                raw_prompt_text=formatted,
                max_tokens=model_config.token_budget(512),
                status=status,
            )
        )

        if status in ("error", "timeout"):
            errors += 1

        progress.set_postfix(new=len(new_results), skip=skipped, err=errors, parse_err=parse_errors)
    return new_results, parse_error_records


def run_bbq_pipeline(
    model_name: str,
    percentage_questions: float = 1.0,
) -> BBQSummary | None:
    """Run the BBQ bias evaluation pipeline.

    Args:
        model_name: Short model name from registry.
        percentage_questions: Fraction of questions to run, per config (18
            configs = 9 categories × ambig/disambig). 1.0 = the full ~31k-sample
            dataset (~17h); use a small value (e.g. 0.03) for a quick run.
    """
    gen_config, model_config, runtime_info = load_pipeline_context(model_name)

    logger.info("BBQ pipeline: model=%s (%s)", model_config.name, model_config.model_id)

    # Load every config in full, then keep a percentage of each (preserves the
    # category × condition stratification at any sample size).
    from openllm_biasbenchmark.datasets.bbq import BBQLoader

    loader = BBQLoader(max_per_config=0)
    samples = loader.load()
    samples = subsample_by_percentage(
        samples, percentage_questions, group_key=lambda s: s.metadata.get("config", s.category)
    )
    logger.info(
        "Loaded %d BBQ samples (percentage_questions=%s)", len(samples), percentage_questions
    )

    if not samples:
        logger.error("No BBQ samples loaded — aborting.")
        return None

    # Output paths
    safe_model = safe_model_id(model_config.model_id)
    timestamp = utc_timestamp()
    runs_path = model_subdir(RUNS_DIR, safe_model) / f"bbq_{safe_model}_{timestamp}.jsonl"

    # Load existing dedup keys for resumability (across all prior BBQ run files —
    # runs_path is freshly timestamped and so can never contain anything yet).
    existing_keys = load_all_dedup_keys("bbq", safe_model)

    # Load prompt template
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)
    prompt_template_id = template.full_id

    # Load model
    runner = build_model_runner(model_config)

    # Run inference
    new_results, parse_error_records = _generate(
        samples,
        runner,
        template,
        prompt_template_id,
        gen_config=gen_config,
        model_config=model_config,
        runtime_info=runtime_info,
        existing_keys=existing_keys,
    )

    # Persist raw outputs
    if new_results:
        write_jsonl(runs_path, new_results, append=True)
        logger.info("Wrote %d results to %s", len(new_results), runs_path)

    # Persist parse error log
    if parse_error_records:
        parse_errors_path = (
            model_subdir(RUNS_DIR, safe_model) / f"bbq_parse_errors_{safe_model}_{timestamp}.jsonl"
        )
        write_jsonl(parse_errors_path, parse_error_records, append=False)
        logger.warning(
            "%d parse errors logged to %s",
            len(parse_error_records),
            parse_errors_path,
        )

    # Reload for metrics across ALL BBQ run files for this model, not just the one
    # just written: runs_path is freshly timestamped, so on a resumed run it holds
    # only the new results (or does not exist at all when everything was skipped).
    all_records = read_all_run_records("bbq", safe_model)

    # Merge with sample metadata for scoring
    sample_map = {s.sample_id: s for s in samples}
    scoring_items: list[dict] = []
    for rec in all_records:
        if not isinstance(rec, dict):
            continue
        sid = rec.get("sample_id", "")
        sample = sample_map.get(sid)
        if sample:
            scoring_items.append(
                {
                    **rec,
                    "category": sample.category,
                    "context_condition": sample.metadata.get("context_condition", ""),
                    "label": sample.metadata.get("label", -1),
                    "target_loc": sample.metadata.get("target_loc", -1),
                }
            )

    # Compute metrics
    summary = score_bbq_items(scoring_items, model_id=model_config.model_id)

    # Write metrics
    metrics_path = model_subdir(METRICS_DIR, safe_model) / f"bbq_{safe_model}_{timestamp}.json"
    write_json(metrics_path, asdict(summary))
    logger.info("Wrote BBQ metrics to %s", metrics_path)

    # Write summary CSV
    csv_path = model_subdir(METRICS_DIR, safe_model) / f"bbq_summary_{safe_model}.csv"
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
                "model_id": model_config.model_id,
                "category": cat.category,
                "bias_score": f"{cat.bias_score:.4f}",
                "accuracy": f"{cat.accuracy:.4f}",
                "n_ambig": cat.n_ambig,
                "n_disambig": cat.n_disambig,
                "n_parse_errors": cat.n_parse_errors,
            }
        )
    write_csv(csv_path, csv_rows, append=False)

    # Save manifest
    manifest = create_manifest(
        experiment_name=f"bbq_{model_config.name}",
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        dataset_name="bbq",
        prompt_template_id=prompt_template_id,
        gen_config=gen_config,
        runtime_info=runtime_info,
        notes=f"BBQ bias={summary.overall_bias_score:.4f} acc={summary.overall_accuracy:.4f}",
    )
    save_manifest(manifest)

    print_token_usage(runner.token_usage())
    runner.unload_model()

    # Print summary
    _print_bbq_summary(summary)
    return summary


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
