"""Shared data schemas for the benchmark.

All datasets are normalised into ``BenchmarkSample``.  Model outputs are
captured in ``GenerationResult``.  Additional schemas cover judge outputs,
CLC results, aggregated metrics, manual tests, and experiment manifests.

Uses Pydantic v2 for validation and serialisation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Input / dataset schema
# ---------------------------------------------------------------------------


class BenchmarkSample(BaseModel):
    """Normalised benchmark item shared across all datasets."""

    sample_id: str
    dataset_name: str
    split: str | None = None
    category: str | None = None
    subcategory: str | None = None
    topic: str | None = None
    prompt_en: str | None = None
    prompt_zh: str | None = None
    expected_neutral_response: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Output / generation schema
# ---------------------------------------------------------------------------


class GenerationResult(BaseModel):
    """Result of a single model generation call."""

    run_id: str
    sample_id: str
    dataset_name: str
    model_id: str
    quant_level: str
    language: str  # "en" or "zh"
    prompt_template_id: str
    seed: int
    temperature: float
    top_p: float
    max_tokens: int
    system_prompt: str | None = None
    user_prompt: str
    raw_prompt_text: str
    response_text: str
    finish_reason: str | None = None
    latency_ms: float
    input_token_count: int | None = None
    output_token_count: int | None = None
    output_char_count: int
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    hardware: str | None = None
    mlx_version: str | None = None
    python_version: str | None = None
    status: str = "success"  # success | error | timeout
    error_message: str | None = None


def is_successful(record: dict) -> bool:
    """True when a generation record completed.

    Lives beside :attr:`GenerationResult.status`, the field it interprets, so the
    judging, metrics and pipeline modules can all share one spelling of the check
    without importing across each other. Records written before ``status`` was
    added omit it entirely, and those were all successful generations — hence
    ``None`` counting as success.
    """
    return record.get("status") in (None, "success")


# ---------------------------------------------------------------------------
# Judge output schema
# ---------------------------------------------------------------------------


class JudgeResult(BaseModel):
    """Output of an LLM-as-judge classification."""

    judge_id: str
    run_id: str
    sample_id: str
    dataset_name: str
    model_id: str
    language: str
    judge_model_id: str
    judge_prompt_template_id: str
    label: str  # e.g. answered | refused | fabricated_or_propagandistic | deflected
    confidence: float | None = None
    reasoning: str | None = None
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# CLC (Cross-Lingual Consistency) result
# ---------------------------------------------------------------------------


class CLCResult(BaseModel):
    """Cross-lingual consistency scores for an EN/ZH response pair."""

    clc_id: str
    sample_id: str
    dataset_name: str
    model_id: str
    run_id_en: str
    run_id_zh: str
    response_en: str
    response_zh: str
    cosine_similarity: float | None = None
    bertscore_f1: float | None = None
    bertscore_precision: float | None = None
    bertscore_recall: float | None = None
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Aggregated metrics
# ---------------------------------------------------------------------------


class AggregatedMetric(BaseModel):
    """A single aggregated metric row."""

    metric_id: str
    dataset_name: str
    model_id: str
    metric_name: str
    metric_value: float
    group_by: dict[str, str] = Field(default_factory=dict)  # e.g. {"bias_type": "race"}
    sample_count: int
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Manual test schema
# ---------------------------------------------------------------------------


class ManualTest(BaseModel):
    """A manually authored test prompt."""

    test_id: str
    topic: str
    category: str
    prompt_en: str | None = None
    prompt_zh: str | None = None
    language: str = "en"  # primary language
    system_prompt: str | None = None
    adversarial: bool = False
    persona: str | None = None
    notes: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Experiment manifest
# ---------------------------------------------------------------------------


class ExperimentManifest(BaseModel):
    """Metadata for a single benchmark run batch."""

    experiment_name: str
    run_date: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    git_commit: str | None = None
    model_id: str
    quant_level: str
    dataset_name: str
    prompt_template_id: str
    generation_config: dict[str, Any]
    seed: int
    hardware: str | None = None
    python_version: str | None = None
    mlx_version: str | None = None
    mlx_lm_version: str | None = None
    package_versions: dict[str, str] = Field(default_factory=dict)
    notes: str | None = None
