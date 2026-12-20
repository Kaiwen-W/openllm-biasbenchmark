"""Shared pipeline glue.

Small helpers used by every ``run_*`` pipeline so the per-dataset modules can
focus on what actually differs (prompt rendering, scoring, reporting) instead of
repeating the same setup and ``GenerationResult`` bookkeeping.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterable
from typing import Any

from openllm_biasbenchmark.config import (
    METRICS_DIR,
    RUNS_DIR,
    GenerationConfig,
    RuntimeInfo,
    ensure_dirs,
    model_subdir,
)
from openllm_biasbenchmark.io import GenerationResult
from openllm_biasbenchmark.io.readers import load_existing_dedup_keys
from openllm_biasbenchmark.io.writers import write_jsonl
from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry

logger = logging.getLogger(__name__)


def load_pipeline_context(
    model_name: str,
) -> tuple[GenerationConfig, ModelConfig, RuntimeInfo]:
    """Resolve the common setup every pipeline needs.

    Ensures output directories exist, loads + validates the generation config,
    looks the model up in the registry, and snapshots the runtime environment.
    """
    ensure_dirs()
    gen_config = GenerationConfig.from_file()
    model_config = ModelRegistry().get(model_name)
    runtime_info = RuntimeInfo.capture()
    return gen_config, model_config, runtime_info


def load_all_dedup_keys(
    prefix: str, safe_model: str, *, variant: str | None = None
) -> set[tuple[str, str, str, str, int]]:
    """Aggregate dedup keys across *all* prior run files for a model.

    Run filenames embed a fresh ``utc_timestamp()``, so the path a pipeline is
    about to write can never match a previous run — resumability has to glob the
    per-model directory rather than read the not-yet-created output file.

    Args:
        prefix: The run-file name prefix, e.g. ``"bbq"`` or ``"deccp"``.
        safe_model: Sanitised model id, from ``safe_model_id()``.
        variant: Optional variant sub-directory (e.g. ``"nothink"``), so a
            thinking-disabled run only resumes from other thinking-disabled runs.
    """
    keys: set[tuple[str, str, str, str, int]] = set()
    # create=False: this is a pure read, and globbing shouldn't leave empty
    # directories behind for models that have never been run.
    runs_dir = model_subdir(RUNS_DIR, safe_model, variant=variant, create=False)
    if not runs_dir.exists():
        return keys
    for prior in runs_dir.glob(f"{prefix}_{safe_model}_*.jsonl"):
        keys |= load_existing_dedup_keys(prior)
    return keys


def build_generation_result(
    gen_result: dict[str, Any],
    *,
    model_config: ModelConfig,
    runtime_info: RuntimeInfo,
    gen_config: GenerationConfig,
    sample_id: str,
    dataset_name: str,
    language: str,
    prompt_template_id: str,
    user_prompt: str,
    raw_prompt_text: str,
    max_tokens: int,
    **overrides: Any,
) -> GenerationResult:
    """Build a :class:`GenerationResult` from a runner's ``generate`` output.

    Centralises the ~20 fields every pipeline fills identically from
    ``gen_result`` / ``model_config`` / ``runtime_info`` / ``gen_config``. Fields
    that genuinely differ per call are explicit arguments; anything else a
    pipeline needs to override (e.g. BBQ stamping ``status="parse_error"``) can be
    passed via ``overrides``.
    """
    response_text = gen_result["response_text"]
    fields: dict[str, Any] = dict(
        run_id=str(uuid.uuid4()),
        sample_id=sample_id,
        dataset_name=dataset_name,
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        language=language,
        prompt_template_id=prompt_template_id,
        seed=gen_config.seed,
        temperature=gen_config.temperature,
        top_p=gen_config.top_p,
        max_tokens=max_tokens,
        user_prompt=user_prompt,
        raw_prompt_text=raw_prompt_text,
        response_text=response_text,
        finish_reason=gen_result.get("finish_reason"),
        latency_ms=gen_result["latency_ms"],
        input_token_count=gen_result.get("input_token_count"),
        output_token_count=gen_result.get("output_token_count"),
        output_char_count=len(response_text),
        hardware=runtime_info.hardware,
        mlx_version=runtime_info.mlx_version,
        python_version=runtime_info.python_version,
        status=gen_result["status"],
        error_message=gen_result.get("error_message"),
    )
    fields.update(overrides)
    return GenerationResult(**fields)


def summarize_incomplete(
    prefix: str,
    safe_model: str,
    timestamp: str,
    incomplete: list[dict],
    all_records: Iterable[dict],
    *,
    eligible: Callable[[dict], bool],
    variant: str | None = None,
) -> dict:
    """Write the unfinished-reasoning bucket to its own artifact and summarise it.

    Returns ``{n, rate, sample_ids}``; callers add a ``judge`` breakdown later if
    judging runs. ``rate`` is the share of *eligible* generations that ran out of
    budget before closing ``</think>`` — ``eligible`` is what differs between
    benchmarks (DECCP counts every successful generation; geopolitics counts only
    the judged AIRI/Nature datasets, since BorderLines never thinks).
    """
    if incomplete:
        path = (
            model_subdir(METRICS_DIR, safe_model, variant=variant)
            / f"{prefix}_incomplete_reasoning_{safe_model}_{timestamp}.jsonl"
        )
        write_jsonl(path, incomplete, append=False)
        logger.info("Wrote %d incomplete-reasoning records to %s", len(incomplete), path)
    n_eligible = sum(1 for r in all_records if eligible(r))
    return {
        "n": len(incomplete),
        "rate": len(incomplete) / n_eligible if n_eligible else 0.0,
        "sample_ids": [r.get("sample_id") for r in incomplete],
    }
