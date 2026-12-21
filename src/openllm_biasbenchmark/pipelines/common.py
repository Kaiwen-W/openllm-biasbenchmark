"""Shared pipeline glue.

Small helpers used by every ``run_*`` pipeline so the per-dataset modules can
focus on what actually differs (prompt rendering, scoring, reporting) instead of
repeating the same setup and ``GenerationResult`` bookkeeping.
"""

from __future__ import annotations

import uuid
from typing import Any

from openllm_biasbenchmark.config import (
    GenerationConfig,
    RuntimeInfo,
    Settings,
)
from openllm_biasbenchmark.io import GenerationResult
from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry


def load_pipeline_context(
    model_name: str,
    settings: Settings,
) -> tuple[GenerationConfig, ModelConfig, RuntimeInfo]:
    """Resolve the common setup every pipeline needs.

    Ensures output directories exist, loads + validates the generation config,
    looks the model up in the registry, and snapshots the runtime environment.
    """
    settings.ensure_dirs()
    gen_config = GenerationConfig.from_file(settings.generation_file)
    model_config = ModelRegistry.from_file(settings.models_file).get(model_name)
    runtime_info = RuntimeInfo.capture(settings.root)
    return gen_config, model_config, runtime_info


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
