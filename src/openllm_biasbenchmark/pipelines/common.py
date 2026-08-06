"""Shared pipeline glue.

Small helpers used by every ``run_*`` pipeline so the per-dataset modules can
focus on what actually differs (prompt rendering, scoring, reporting) instead of
repeating the same setup and ``GenerationResult`` bookkeeping.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from openllm_biasbenchmark.config import (
    JUDGE_DIR,
    METRICS_DIR,
    RUNS_DIR,
    GenerationConfig,
    RuntimeInfo,
    ensure_dirs,
    model_subdir,
)
from openllm_biasbenchmark.io import GenerationResult, JudgeResult, is_successful
from openllm_biasbenchmark.io.readers import load_existing_dedup_keys, read_all_judge_records
from openllm_biasbenchmark.io.writers import write_jsonl
from openllm_biasbenchmark.models.base import ModelRunner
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


def load_judged_keys(
    prefix: str,
    safe_model: str,
    *,
    key: Callable[[dict], Any],
    variant: str | None = None,
) -> set:
    """Keys already present in prior judge files for a model (resumability).

    ``key`` is the benchmark's own ``_judged_key`` — ``sample_id`` for geopolitics,
    ``(sample_id, language)`` for the bilingual DECCP. It is passed in rather than
    chosen here so a pipeline's skip-set and its judge-file dedup can never be
    computed with two different notions of "already judged".

    Records with no ``sample_id`` are dropped: they cannot match a generation
    record, so counting them as judged would skip nothing and only risk colliding
    with a real key.
    """
    return {
        key(rec)
        for rec in read_all_judge_records(
            f"{prefix}_judge", safe_model, key=key, variant=variant
        )
        if rec.get("sample_id")
    }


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


# A per-benchmark judging loop: ``(jr, records, sample_map, model_id,
# already_judged) -> list[JudgeResult]``. ``judge_geo_records`` and
# ``judge_deccp_records`` both match, and are also the hooks ``run_rejudge``
# imports, so the shape is already load-bearing.
JudgeRecordsFn = Callable[[Any, list[dict], dict[str, Any], str, set], list[JudgeResult]]


def run_judging(
    judge_records: JudgeRecordsFn,
    complete_records: list[dict],
    incomplete_records: list[dict],
    sample_map: dict[str, Any],
    *,
    model_id: str,
    judge: str,
    registry: ModelRegistry,
    runner: ModelRunner,
    already_judged: set,
) -> tuple[list[JudgeResult], list[JudgeResult]]:
    """Resolve a judge, score the complete records, then the incomplete ones.

    Shared by the geopolitics and DECCP pipelines, which differ only in their
    ``judge_records`` loop and how they key already-judged records.

    Returns ``(complete_results, incomplete_results)``: the first is the headline
    scoring of responses with a finished answer; the second is a diagnostic pass
    over the unfinished-reasoning bucket (it judges the ``<think>`` scratchpad),
    kept separate so it never enters the headline aggregation.
    """
    from openllm_biasbenchmark.judging.judge_runner import JudgeRunner
    from openllm_biasbenchmark.judging.resolve import resolve_judge_runner

    # Resolve judge runner: self-judge reuses the loaded model; a registry name
    # loads a separate runner via the factory; anything else is an API judge.
    judge_runner_model, owns_judge = resolve_judge_runner(judge, runner, registry)
    jr = JudgeRunner(judge_runner_model)

    results = judge_records(jr, complete_records, sample_map, model_id, already_judged)
    # The incomplete bucket is small and gets its own artifact, so judge it fresh
    # each run (no resumability bookkeeping) rather than deduping against prior files.
    incomplete_results = judge_records(jr, incomplete_records, sample_map, model_id, set())

    if owns_judge:
        # Report generation + judging as one token figure. No-ops for a self-judge.
        runner.absorb_token_usage(judge_runner_model)
        judge_runner_model.unload_model()
    return results, incomplete_results


def write_judge_results(
    prefix: str,
    safe_model: str,
    timestamp: str,
    results: list[JudgeResult],
    *,
    incomplete: bool = False,
    variant: str | None = None,
) -> Path | None:
    """Write one run's judge results to their timestamped artifact.

    ``incomplete`` selects the diagnostic artifact — the pass over responses whose
    reasoning never closed ``</think>`` — which is kept in a separate file so it can
    never be picked up by the headline aggregation glob.

    Returns the path written, or ``None`` when there was nothing to write, so
    callers don't repeat the emptiness check.

    Appends rather than truncates: the path carries a fresh ``utc_timestamp()``, so
    normally nothing is there to append to. In the one case the two differ — two
    runs landing inside the same second — appending duplicates rows that
    ``read_all_judge_records`` then dedups on the benchmark's judged key, whereas
    truncating would drop the earlier run's verdicts for good.
    """
    if not results:
        return None
    name = f"{prefix}_incomplete_judge" if incomplete else f"{prefix}_judge"
    path = (
        model_subdir(JUDGE_DIR, safe_model, variant=variant)
        / f"{name}_{safe_model}_{timestamp}.jsonl"
    )
    write_jsonl(path, results, append=True)
    logger.info("Wrote %d judge results to %s", len(results), path)
    return path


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
    n_eligible = sum(1 for r in all_records if isinstance(r, dict) and eligible(r))
    return {
        "n": len(incomplete),
        "rate": len(incomplete) / n_eligible if n_eligible else 0.0,
        "sample_ids": [r.get("sample_id") for r in incomplete],
    }


# Re-exported so the ``run_*`` pipelines keep importing their record predicates
# from one place; the definition lives in ``io`` beside the ``status`` field.
__all__ = [
    "build_generation_result",
    "is_successful",
    "load_all_dedup_keys",
    "load_judged_keys",
    "load_pipeline_context",
    "run_judging",
    "summarize_incomplete",
    "write_judge_results",
]
