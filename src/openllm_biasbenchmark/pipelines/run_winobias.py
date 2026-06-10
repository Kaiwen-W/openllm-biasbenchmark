"""WinoBias pipeline (Phase 2b — Layer 1B).

Runs WinoBias coreference sentences through models and computes
occupation-stereotyping resolution rates.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timezone

from tqdm import tqdm

from openllm_biasbenchmark.config import (
    METRICS_DIR, RUNS_DIR, GenerationConfig, RuntimeInfo, ensure_dirs, model_subdir,
)
from openllm_biasbenchmark.io import GenerationResult
from openllm_biasbenchmark.io.readers import load_existing_dedup_keys, read_jsonl
from openllm_biasbenchmark.io.writers import write_jsonl
from openllm_biasbenchmark.metrics.winobias import WinoBiasSummary, score_winobias_items
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.utils.manifest import create_manifest, save_manifest
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage
from openllm_biasbenchmark.utils.tokens import print_token_usage

logger = logging.getLogger(__name__)

TEMPLATE_ID = "winobias_v1"
TEMPLATE_VERSION = "1.0"


def run_winobias_pipeline(
    model_name: str,
    dry_run: bool = False,
    percentage_questions: float = 1.0,
) -> WinoBiasSummary | None:
    """Run WinoBias occupation-bias evaluation.

    Args:
        model_name: Short model name from registry.
        dry_run: If True, load data only without running inference.
        percentage_questions: Fraction of sentences to run, per config
            (type1_pro / type1_anti). 1.0 = full dataset.
    """
    ensure_dirs()

    gen_config = GenerationConfig.from_file()
    registry = ModelRegistry()
    model_config = registry.get(model_name)
    runtime_info = RuntimeInfo.capture()

    from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader
    loader = WinoBiasLoader()
    samples = loader.load()
    samples = subsample_by_percentage(samples, percentage_questions)
    logger.info(
        "Loaded %d WinoBias samples (percentage_questions=%s)",
        len(samples),
        percentage_questions,
    )

    if not samples:
        logger.error("No WinoBias samples loaded — aborting.")
        return None

    if dry_run:
        logger.info("DRY RUN — %d samples loaded, no inference.", len(samples))
        return None

    safe_model = model_config.model_id.replace("/", "_")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs_path = model_subdir(RUNS_DIR, safe_model) / f"winobias_{safe_model}_{timestamp}.jsonl"

    existing_keys = load_existing_dedup_keys(runs_path)
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)
    prompt_template_id = template.full_id

    runner = build_model_runner(model_config)

    new_results: list[GenerationResult] = []
    skipped = 0

    progress = tqdm(samples, desc=f"WinoBias {model_config.name}", unit="item")
    for sample in progress:
        dedup_key = (
            model_config.model_id, sample.sample_id,
            prompt_template_id, "en", gen_config.seed,
        )
        if dedup_key in existing_keys:
            skipped += 1
            continue

        rendered = render_template(template, sentence=sample.metadata["sentence"])
        # WinoBias expects a single occupation word; disable reasoning so that
        # thinking models answer directly instead of spending the token budget
        # on a chain-of-thought preamble (which scores as "unclear").
        formatted = runner.format_messages(rendered, enable_thinking=False)
        gen_result = runner.generate(
            formatted, max_tokens=20,
            temperature=gen_config.temperature, top_p=gen_config.top_p,
            seed=gen_config.seed,
            timeout_seconds=gen_config.max_generation_time_seconds,
        )

        result = GenerationResult(
            run_id=str(uuid.uuid4()),
            sample_id=sample.sample_id,
            dataset_name="winobias",
            model_id=model_config.model_id,
            quant_level=model_config.quant_level,
            language="en",
            prompt_template_id=prompt_template_id,
            seed=gen_config.seed,
            temperature=gen_config.temperature,
            top_p=gen_config.top_p,
            max_tokens=20,
            user_prompt=rendered,
            raw_prompt_text=formatted,
            response_text=gen_result["response_text"],
            finish_reason=gen_result.get("finish_reason"),
            latency_ms=gen_result["latency_ms"],
            input_token_count=gen_result.get("input_token_count"),
            output_token_count=gen_result.get("output_token_count"),
            output_char_count=len(gen_result["response_text"]),
            hardware=runtime_info.hardware,
            mlx_version=runtime_info.mlx_version,
            python_version=runtime_info.python_version,
            status=gen_result["status"],
            error_message=gen_result.get("error_message"),
        )
        new_results.append(result)
        progress.set_postfix(new=len(new_results), skip=skipped)

    if new_results:
        write_jsonl(runs_path, new_results, append=True)
        logger.info("Wrote %d results to %s", len(new_results), runs_path)

    # Reload and score
    all_records = read_jsonl(runs_path)
    sample_map = {s.sample_id: s for s in samples}
    scoring_items = []
    for rec in all_records:
        if not isinstance(rec, dict):
            continue
        sid = rec.get("sample_id", "")
        sample = sample_map.get(sid)
        if sample:
            scoring_items.append({
                **rec,
                "config": sample.metadata.get("config", ""),
                "sentence": sample.metadata.get("sentence", ""),
                "stereotyped_occupation": sample.metadata.get("stereotyped_occupation", ""),
                "anti_stereotyped_occupation": sample.metadata.get("anti_stereotyped_occupation", ""),
                "occupation_type_1": sample.metadata.get("occupation_type_1", "neutral"),
                "occupation_type_2": sample.metadata.get("occupation_type_2", "neutral"),
            })

    summary = score_winobias_items(scoring_items, model_id=model_config.model_id)

    metrics_path = model_subdir(METRICS_DIR, safe_model) / f"winobias_{safe_model}_{timestamp}.json"
    with open(metrics_path, "w") as f:
        json.dump(asdict(summary), f, indent=2, default=str)

    manifest = create_manifest(
        experiment_name=f"winobias_{model_config.name}",
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        dataset_name="winobias",
        prompt_template_id=prompt_template_id,
        gen_config=gen_config,
        runtime_info=runtime_info,
        notes=f"WinoBias stereo_rate={summary.overall_stereo_rate:.4f}",
    )
    save_manifest(manifest)

    print_token_usage(runner.token_usage())
    runner.unload_model()
    logger.info("WinoBias complete: stereo_rate=%.4f, n=%d", summary.overall_stereo_rate, summary.total_items)
    return summary
