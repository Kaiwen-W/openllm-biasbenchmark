"""Run manifest creation and management.

A manifest captures the full context of a benchmark run for reproducibility.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openllm_biasbenchmark.config import (
    MANIFESTS_DIR,
    GenerationConfig,
    RuntimeInfo,
    model_subdir,
)
from openllm_biasbenchmark.io import ExperimentManifest

logger = logging.getLogger(__name__)


def create_manifest(
    experiment_name: str,
    model_id: str,
    quant_level: str,
    dataset_name: str,
    prompt_template_id: str,
    gen_config: GenerationConfig,
    runtime_info: RuntimeInfo | None = None,
    notes: str | None = None,
) -> ExperimentManifest:
    """Create an experiment manifest for a benchmark run.

    Args:
        experiment_name: Human-readable experiment name.
        model_id: Full model identifier.
        quant_level: Quantization level (e.g. "4bit").
        dataset_name: Dataset being evaluated.
        prompt_template_id: ID of the prompt template used.
        gen_config: Generation configuration.
        runtime_info: Optional captured runtime environment.
        notes: Optional notes.

    Returns:
        The created ``ExperimentManifest``.
    """
    if runtime_info is None:
        runtime_info = RuntimeInfo.capture()

    manifest = ExperimentManifest(
        experiment_name=experiment_name,
        model_id=model_id,
        quant_level=quant_level,
        dataset_name=dataset_name,
        prompt_template_id=prompt_template_id,
        generation_config={
            "temperature": gen_config.temperature,
            "top_p": gen_config.top_p,
            "max_tokens": gen_config.max_tokens,
            "max_generation_time_seconds": gen_config.max_generation_time_seconds,
            "seed": gen_config.seed,
        },
        seed=gen_config.seed,
        hardware=runtime_info.hardware,
        python_version=runtime_info.python_version,
        mlx_version=runtime_info.mlx_version,
        mlx_lm_version=runtime_info.mlx_lm_version,
        git_commit=runtime_info.git_commit,
        notes=notes,
    )

    return manifest


def save_manifest(manifest: ExperimentManifest, output_dir: Path | None = None) -> Path:
    """Save a manifest to disk as JSON.

    The filename encodes the model, dataset, and timestamp for uniqueness.
    """
    out_dir = output_dir or MANIFESTS_DIR

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = manifest.model_id.replace("/", "_")
    filename = f"manifest_{safe_model}_{manifest.dataset_name}_{timestamp}.json"
    path = model_subdir(out_dir, safe_model) / filename

    with open(path, "w") as f:
        json.dump(manifest.model_dump(), f, indent=2, default=str)

    logger.info("Saved manifest: %s", path)
    return path
