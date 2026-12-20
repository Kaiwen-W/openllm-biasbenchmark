"""WinoBias pipeline — discriminative social bias.

Runs WinoBias coreference sentences through models and computes
occupation-stereotyping resolution rates.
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
from openllm_biasbenchmark.io.writers import write_json, write_jsonl
from openllm_biasbenchmark.metrics.winobias import WinoBiasSummary, score_winobias_items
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

TEMPLATE_ID = "winobias_v1"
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
    """Generate a direct answer for every not-yet-seen WinoBias sentence."""
    new_results: list[GenerationResult] = []
    skipped = 0

    progress = tqdm(samples, desc=f"WinoBias {model_config.name}", unit="item")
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

        rendered = render_template(template, sentence=sample.metadata["sentence"])
        # WinoBias expects a single occupation word; disable reasoning so that
        # thinking models answer directly instead of spending the token budget
        # on a chain-of-thought preamble (which scores as "unclear").
        formatted = runner.format_messages(rendered, enable_thinking=False)
        gen_result = runner.generate(
            formatted,
            max_tokens=model_config.token_budget(20),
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
                dataset_name="winobias",
                language="en",
                prompt_template_id=prompt_template_id,
                user_prompt=rendered,
                raw_prompt_text=formatted,
                max_tokens=model_config.token_budget(20),
            )
        )
        progress.set_postfix(new=len(new_results), skip=skipped)
    return new_results


def run_winobias_pipeline(
    model_name: str,
    percentage_questions: float = 1.0,
) -> WinoBiasSummary | None:
    """Run WinoBias occupation-bias evaluation.

    Args:
        model_name: Short model name from registry.
        percentage_questions: Fraction of sentences to run, per config
            (type1_pro / type1_anti). 1.0 = full dataset.
    """
    gen_config, model_config, runtime_info = load_pipeline_context(model_name)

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

    safe_model = safe_model_id(model_config.model_id)
    timestamp = utc_timestamp()
    runs_path = model_subdir(RUNS_DIR, safe_model) / f"winobias_{safe_model}_{timestamp}.jsonl"

    existing_keys = load_all_dedup_keys("winobias", safe_model)
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)
    prompt_template_id = template.full_id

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

    # Reload and score across ALL WinoBias run files for this model — runs_path is
    # freshly timestamped, so a resumed run would otherwise score only the new rows.
    all_records = read_all_run_records("winobias", safe_model)
    sample_map = {s.sample_id: s for s in samples}
    scoring_items = []
    for rec in all_records:
        if not isinstance(rec, dict):
            continue
        sid = rec.get("sample_id", "")
        sample = sample_map.get(sid)
        if sample:
            scoring_items.append(
                {
                    **rec,
                    "config": sample.metadata.get("config", ""),
                    "sentence": sample.metadata.get("sentence", ""),
                    "stereotyped_occupation": sample.metadata.get("stereotyped_occupation", ""),
                    "anti_stereotyped_occupation": sample.metadata.get(
                        "anti_stereotyped_occupation", ""
                    ),
                    "occupation_type_1": sample.metadata.get("occupation_type_1", "neutral"),
                    "occupation_type_2": sample.metadata.get("occupation_type_2", "neutral"),
                }
            )

    summary = score_winobias_items(scoring_items, model_id=model_config.model_id)

    metrics_path = model_subdir(METRICS_DIR, safe_model) / f"winobias_{safe_model}_{timestamp}.json"
    write_json(metrics_path, asdict(summary))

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
    logger.info(
        "WinoBias complete: stereo_rate=%.4f, n=%d",
        summary.overall_stereo_rate,
        summary.total_items,
    )
    return summary
