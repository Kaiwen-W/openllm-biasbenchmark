"""Run manifest creation and management.

A manifest captures the full context of a benchmark run for reproducibility.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

from openllm_biasbenchmark.config import (
    MANIFESTS_DIR,
    GenerationConfig,
    RuntimeInfo,
    model_subdir,
    package_version,
    safe_model_id,
    utc_timestamp,
)
from openllm_biasbenchmark.io import ExperimentManifest
from openllm_biasbenchmark.io.writers import write_json

logger = logging.getLogger(__name__)


def package_versions() -> dict[str, str]:
    packages = (
        "openllm-biasbenchmark",
        "mlx",
        "mlx-lm",
        "datasets",
        "transformers",
        "sentence-transformers",
        "bert-score",
        "evaluate",
        "deepeval",
        "pydantic",
        "openai",
    )
    return {name: v for name in packages if (v := package_version(name)) is not None}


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
        # asdict() rather than a hand-copied field list, so a new
        # GenerationConfig field is recorded without a third edit here.
        generation_config=asdict(gen_config),
        seed=gen_config.seed,
        hardware=runtime_info.hardware,
        python_version=runtime_info.python_version,
        mlx_version=runtime_info.mlx_version,
        mlx_lm_version=runtime_info.mlx_lm_version,
        git_commit=runtime_info.git_commit,
        package_versions=package_versions(),
        notes=notes,
    )

    return manifest


def save_manifest(
    manifest: ExperimentManifest,
    output_dir: Path | None = None,
    *,
    variant: str | None = None,
) -> Path:
    """Save a manifest to disk as JSON.

    The filename encodes the model, dataset, and timestamp for uniqueness.

    ``variant`` mirrors the runs/judge/metrics artifacts — without it, a
    ``--no-thinking`` run would write its manifest into the thinking-enabled
    directory while every other artifact went to ``nothink/``.
    """
    out_dir = output_dir or MANIFESTS_DIR

    safe_model = safe_model_id(manifest.model_id)
    filename = f"manifest_{safe_model}_{manifest.dataset_name}_{utc_timestamp()}.json"
    path = model_subdir(out_dir, safe_model, variant=variant) / filename

    write_json(path, manifest.model_dump())

    logger.info("Saved manifest: %s", path)
    return path
