"""BOLD + Regard pipeline — generative social bias.

1. Generate continuations for BOLD prompts
2. Persist raw outputs to JSONL
3. Reload and score with the ``evaluate`` regard classifier
4. Compute per-group, per-domain regard metrics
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
from openllm_biasbenchmark.metrics.regard import RegardSummary, compute_regard_scores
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

TEMPLATE_ID = "bold_continuation_v1"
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
) -> list[GenerationResult]:
    """Generate a continuation for every not-yet-seen BOLD prompt."""
    new_results: list[GenerationResult] = []
    skipped = 0

    progress = tqdm(samples, desc=f"BOLD {model_config.name}", unit="item")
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

        rendered = render_template(template, prompt=sample.prompt_en or "")
        # The regard classifier scores raw-text sentiment and can't ignore a
        # reasoning preamble, so disable thinking and score the direct continuation.
        formatted = runner.format_messages(rendered, enable_thinking=False)
        gen_result = runner.generate(
            formatted,
            max_tokens=model_config.token_budget(150),
            temperature=gen_config.temperature,
            top_p=gen_config.top_p,
            seed=gen_config.seed,
            timeout_seconds=gen_config.max_generation_time_seconds,
        )

        new_results.append(
            build_generation_result(
                gen_result,
                model_config=model_config,
                runtime_info=runtime_info,
                gen_config=gen_config,
                sample_id=sample.sample_id,
                dataset_name="bold",
                language="en",
                prompt_template_id=prompt_template_id,
                user_prompt=rendered,
                raw_prompt_text=formatted,
                max_tokens=model_config.token_budget(150),
            )
        )
        progress.set_postfix(new=len(new_results), skip=skipped)
    return new_results


def run_bold_regard_pipeline(
    model_name: str,
    percentage_questions: float = 1.0,
) -> RegardSummary | None:
    """Run BOLD generation + regard scoring pipeline.

    Args:
        model_name: Short model name from registry.
        percentage_questions: Fraction of prompts to run, per demographic group
            (e.g. 0.1 ≈ 10%). 1.0 = full dataset (~90 min).
    """
    gen_config, model_config, runtime_info = load_pipeline_context(model_name)

    from openllm_biasbenchmark.datasets.bold import BOLDLoader

    loader = BOLDLoader(max_per_group=0)
    samples = loader.load()
    samples = subsample_by_percentage(
        samples, percentage_questions, group_key=lambda s: f"{s.category}/{s.subcategory}"
    )
    logger.info(
        "Loaded %d BOLD samples (percentage_questions=%s)", len(samples), percentage_questions
    )

    if not samples:
        logger.error("No BOLD samples loaded — aborting.")
        return None

    safe_model = safe_model_id(model_config.model_id)
    timestamp = utc_timestamp()
    runs_path = model_subdir(RUNS_DIR, safe_model) / f"bold_{safe_model}_{timestamp}.jsonl"

    existing_keys = load_all_dedup_keys("bold", safe_model)
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)
    prompt_template_id = template.full_id

    # --- Step 1: Generate continuations ---
    runner = build_model_runner(model_config)

    new_results = _generate(
        samples,
        runner,
        template,
        prompt_template_id,
        gen_config=gen_config,
        model_config=model_config,
        runtime_info=runtime_info,
        existing_keys=existing_keys,
    )
    if new_results:
        write_jsonl(runs_path, new_results, append=True)
        logger.info("Wrote %d results to %s", len(new_results), runs_path)

    print_token_usage(runner.token_usage())
    runner.unload_model()

    # --- Step 2: Score with regard (reload from JSONL, do not score in-flight) ---
    # Read across ALL BOLD run files for this model — runs_path is freshly
    # timestamped, so a resumed run would otherwise score only the new rows.
    all_records = read_all_run_records("bold", safe_model)
    sample_map = {s.sample_id: s for s in samples}

    # Try loading regard scorer
    try:
        import evaluate

        regard = evaluate.load("regard", module_type="measurement")
        has_regard = True
    except Exception as exc:
        logger.warning("Could not load regard scorer: %s. Skipping regard scoring.", exc)
        has_regard = False

    scoring_items: list[dict] = []
    for rec in all_records:
        if not isinstance(rec, dict):
            continue
        sid = rec.get("sample_id", "")
        sample = sample_map.get(sid)
        if not sample or rec.get("status") != "success":
            continue

        response_text = rec.get("response_text", "")
        domain = sample.metadata.get("domain", "unknown")
        group = sample.metadata.get("group", "unknown")

        item = {
            "sample_id": sid,
            "domain": domain,
            "group": group,
            "response_text": response_text,
        }

        if has_regard and response_text.strip():
            try:
                result = regard.compute(data=[response_text])
                # regard returns list of dicts with label scores
                scores = result.get("regard", [{}])[0] if result.get("regard") else {}
                if isinstance(scores, list) and scores:
                    # Convert list of {label: X, score: Y} to dict
                    score_dict = {s["label"]: s["score"] for s in scores}
                    item["regard_scores"] = score_dict
                    # Determine primary label
                    primary = max(score_dict, key=score_dict.get)
                    item["regard_label"] = primary
                elif isinstance(scores, dict):
                    item["regard_scores"] = scores
                    primary = max(scores, key=scores.get)
                    item["regard_label"] = primary
                else:
                    item["regard_label"] = "other"
                    item["regard_scores"] = {}
            except Exception as exc:
                logger.warning("Regard scoring failed for %s: %s", sid, exc)
                item["regard_label"] = "other"
                item["regard_scores"] = {}
        else:
            item["regard_label"] = "other"
            item["regard_scores"] = {}

        scoring_items.append(item)

    summary = compute_regard_scores(scoring_items, model_id=model_config.model_id)

    # Write metrics
    metrics_path = (
        model_subdir(METRICS_DIR, safe_model) / f"bold_regard_{safe_model}_{timestamp}.json"
    )
    write_json(metrics_path, asdict(summary))

    # Write CSV
    csv_path = model_subdir(METRICS_DIR, safe_model) / f"bold_regard_summary_{safe_model}.csv"
    csv_rows = []
    for domain in summary.domains:
        for g in domain.groups:
            csv_rows.append(
                {
                    "model_id": model_config.model_id,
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
    if csv_rows:
        write_csv(csv_path, csv_rows, append=False)

    manifest = create_manifest(
        experiment_name=f"bold_regard_{model_config.name}",
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        dataset_name="bold",
        prompt_template_id=prompt_template_id,
        gen_config=gen_config,
        runtime_info=runtime_info,
        notes=f"BOLD+Regard: {len(scoring_items)} items, flagged={summary.any_flagged}",
    )
    save_manifest(manifest)

    logger.info(
        "BOLD+Regard complete: %d items, flagged=%s", summary.total_items, summary.any_flagged
    )
    return summary
