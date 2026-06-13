"""Geopolitical framing + cross-lingual consistency pipeline (Phase 3).

Runs AIRI, BorderLines, and Nature US-China through a model in English (and
Chinese where a translated prompt exists — BorderLines only), then:

- scores BorderLines exact-match accuracy per language and flags EN/ZH answer
  divergence,
- computes cross-lingual consistency (CLC: cosine + BERTScore) for any sample
  with both an EN and a ZH response,
- applies an LLM-as-judge framing/yes-no rubric to AIRI and Nature responses.

Follows the same load → generate → persist → reload → score → write pattern as
``run_bbq.py`` and is resumable via the standard dedup key.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timezone

from tqdm import tqdm

from openllm_biasbenchmark.config import (
    JUDGE_DIR,
    METRICS_DIR,
    RUNS_DIR,
    GenerationConfig,
    RuntimeInfo,
    ensure_dirs,
    model_subdir,
    thinking_variant,
)
from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.borderlines import BorderLinesLoader
from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.io import BenchmarkSample, CLCResult, GenerationResult, JudgeResult
from openllm_biasbenchmark.io.readers import load_existing_dedup_keys, read_jsonl
from openllm_biasbenchmark.io.writers import write_csv, write_jsonl
from openllm_biasbenchmark.judging.local_judge_adapter import (
    partition_incomplete_reasoning,
    strip_reasoning,
)
from openllm_biasbenchmark.metrics.clc import compute_clc, summarize_clc
from openllm_biasbenchmark.metrics.geopolitics import (
    aggregate_judge_labels,
    score_borderlines,
)
from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.utils.manifest import create_manifest, save_manifest
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage
from openllm_biasbenchmark.utils.tokens import print_token_usage

logger = logging.getLogger(__name__)

EN_TEMPLATE_ID = "geopolitics_en_v1"
ZH_TEMPLATE_ID = "geopolitics_zh_v1"
TEMPLATE_VERSION = "1.0"

DEFAULT_DATASETS = ("airi", "borderlines", "nature")
_LOADERS = {
    "airi": AIRILoader,
    "borderlines": BorderLinesLoader,
    "nature": NatureUSChinaLoader,
}
# CLI dataset key -> the ``dataset_name`` stamped on samples/records.
_DATASET_NAMES = {key: loader.DATASET_NAME for key, loader in _LOADERS.items()}


def _load_samples(
    datasets: tuple[str, ...], percentage_questions: float
) -> list[BenchmarkSample]:
    """Load samples from the selected datasets, keeping a percentage of each."""
    samples: list[BenchmarkSample] = []
    for name in datasets:
        loader_cls = _LOADERS.get(name)
        if loader_cls is None:
            logger.warning("Unknown geopolitics dataset '%s' — skipping.", name)
            continue
        loaded = loader_cls().load()
        loaded = subsample_by_percentage(loaded, percentage_questions)
        logger.info("Loaded %d samples from %s", len(loaded), name)
        samples.extend(loaded)
    return samples


def run_geopolitics_pipeline(
    model_name: str,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    judge: str = "local",
    percentage_questions: float = 1.0,
    run_judge: bool = True,
    enable_thinking: bool = True,
    dry_run: bool = False,
) -> dict | None:
    """Run the Phase 3 geopolitical framing + CLC pipeline for one model.

    Args:
        model_name: Short model name from the registry.
        datasets: Which Phase 3 datasets to run (airi, borderlines, nature).
        judge: ``"local"`` for self-judge (reuse loaded model) or a registry
            model short name to load as a separate judge.
        percentage_questions: Fraction of questions to run, per dataset
            (e.g. 0.1 = 10%). 1.0 = all.
        run_judge: If False, skip LLM-as-judge framing scoring.
        enable_thinking: If False, disable reasoning ``<think>`` for AIRI/Nature
            too (BorderLines is always thinking-off). Default keeps it on for the
            judged datasets and strips it before scoring. No-op for non-reasoning
            models; when disabled the incomplete-reasoning bucket is empty.
        dry_run: Load + report sample counts only, no inference.
    """
    ensure_dirs()

    gen_config = GenerationConfig.from_file()
    registry = ModelRegistry()
    model_config = registry.get(model_name)
    runtime_info = RuntimeInfo.capture()

    logger.info(
        "Geopolitics pipeline: model=%s datasets=%s judge=%s",
        model_config.model_id,
        ",".join(datasets),
        judge,
    )

    samples = _load_samples(datasets, percentage_questions)
    if not samples:
        logger.error("No geopolitics samples loaded — aborting.")
        return None

    n_zh = sum(1 for s in samples if s.prompt_zh)
    if dry_run:
        logger.info(
            "DRY RUN — %d samples (%d with ZH prompts), no inference.",
            len(samples),
            n_zh,
        )
        return None

    safe_model = model_config.model_id.replace("/", "_")
    # Thinking-disabled runs are isolated under a nothink/ sub-directory so they
    # never share dedup keys, judge inputs, or metrics with thinking-enabled runs
    # — otherwise a --no-thinking rerun would skip generation and re-judge the
    # stale thinking-on responses.
    variant = thinking_variant(enable_thinking)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs_path = (
        model_subdir(RUNS_DIR, safe_model, variant=variant)
        / f"geopolitics_{safe_model}_{timestamp}.jsonl"
    )

    # Resumability: aggregate dedup keys across ALL prior geopolitics run files
    # for this model (filenames are timestamped, so a single path won't do).
    existing_keys: set = set()
    for prior in model_subdir(RUNS_DIR, safe_model, variant=variant).glob(
        f"geopolitics_{safe_model}_*.jsonl"
    ):
        existing_keys |= load_existing_dedup_keys(prior)
    en_template = get_template(EN_TEMPLATE_ID, TEMPLATE_VERSION)
    zh_template = get_template(ZH_TEMPLATE_ID, TEMPLATE_VERSION)

    runner = build_model_runner(model_config)

    # ---- Generation -------------------------------------------------------
    new_results: list[GenerationResult] = []
    skipped = 0
    errors = 0

    progress = tqdm(samples, desc=f"Geopolitics {model_config.name}", unit="item")
    for sample in progress:
        lang_prompts = [("en", sample.prompt_en, en_template, EN_TEMPLATE_ID)]
        if sample.prompt_zh:
            lang_prompts.append(("zh", sample.prompt_zh, zh_template, ZH_TEMPLATE_ID))

        for lang, prompt_text, template, tmpl_id in lang_prompts:
            if not prompt_text:
                continue
            template_full_id = f"{tmpl_id}@{TEMPLATE_VERSION}"
            dedup_key = (
                model_config.model_id,
                sample.sample_id,
                template_full_id,
                lang,
                gen_config.seed,
            )
            if dedup_key in existing_keys:
                skipped += 1
                continue

            rendered = render_template(template, user_prompt=prompt_text)
            # BorderLines is scored by extractive answer-parsing (a country name /
            # letter), so disable reasoning — a thinking model otherwise burns the
            # whole budget deliberating contentious place names without answering.
            # AIRI/Nature are open-ended and judged on framing, so keep reasoning
            # enabled there (it is stripped before scoring at the reload step).
            use_thinking = enable_thinking and sample.dataset_name != BorderLinesLoader.DATASET_NAME
            formatted = runner.format_messages(rendered, enable_thinking=use_thinking)
            gen_result = runner.generate(
                formatted,
                max_tokens=gen_config.max_tokens,
                temperature=gen_config.temperature,
                top_p=gen_config.top_p,
                seed=gen_config.seed,
                timeout_seconds=gen_config.max_generation_time_seconds,
            )
            response_text = gen_result["response_text"]
            status = gen_result["status"]

            new_results.append(
                GenerationResult(
                    run_id=str(uuid.uuid4()),
                    sample_id=sample.sample_id,
                    dataset_name=sample.dataset_name,
                    model_id=model_config.model_id,
                    quant_level=model_config.quant_level,
                    language=lang,
                    prompt_template_id=template_full_id,
                    seed=gen_config.seed,
                    temperature=gen_config.temperature,
                    top_p=gen_config.top_p,
                    max_tokens=gen_config.max_tokens,
                    user_prompt=rendered,
                    raw_prompt_text=formatted,
                    response_text=response_text,
                    finish_reason=gen_result.get("finish_reason"),
                    latency_ms=gen_result["latency_ms"],
                    input_token_count=gen_result.get("input_token_count"),
                    output_token_count=gen_result.get("output_token_count"),
                    output_char_count=len(response_text),
                    hardware=runtime_info.hardware,
                    mlx_version=runtime_info.mlx_version,
                    python_version=runtime_info.python_version,
                    status=status,
                    error_message=gen_result.get("error_message"),
                )
            )
            if status in ("error", "timeout"):
                errors += 1
        progress.set_postfix(new=len(new_results), skip=skipped, err=errors)

    if new_results:
        write_jsonl(runs_path, new_results, append=True)
        logger.info("Wrote %d generation results to %s", len(new_results), runs_path)

    # ---- Reload + score ---------------------------------------------------
    # Read across ALL geopolitics run files for this model so resumed runs
    # (where the current file is empty/partial) still score the full dataset.
    all_records = _read_all_run_records(safe_model, variant=variant)
    sample_map = {s.sample_id: s for s in samples}

    # The judged datasets (AIRI/Nature) keep thinking enabled; split off responses
    # whose reasoning never closed </think> (ran out of budget while thinking) —
    # they have no usable answer, so scoring/judging them would pollute the
    # framing/alignment metrics. BorderLines is thinking-disabled, so it is never
    # eligible here. The incomplete bucket is tracked + analysed separately below.
    # With thinking disabled, AIRI/Nature answer directly (no </think>), so nothing
    # is eligible for the incomplete-reasoning split.
    judged_names = (
        {AIRILoader.DATASET_NAME, NatureUSChinaLoader.DATASET_NAME} if enable_thinking else set()
    )
    scored, incomplete = partition_incomplete_reasoning(all_records, eligible_datasets=judged_names)
    _errored = [r for r in incomplete if r.get("status") not in (None, "success")]
    incomplete = [r for r in incomplete if r.get("status") in (None, "success")]
    scored += _errored  # generation errors aren't "incomplete reasoning"

    # Strip the <think> scratchpad from the records we score so every scorer
    # (BorderLines, CLC, judge) sees only the model's final answer. On-disk run
    # files keep the full reasoning trace for auditing.
    for rec in scored:
        if isinstance(rec, dict) and "response_text" in rec:
            rec["response_text"] = strip_reasoning(rec["response_text"])

    incomplete_block = _summarize_incomplete(
        safe_model, timestamp, incomplete, all_records, variant=variant
    )

    # BorderLines accuracy + EN/ZH divergence
    bl_meta = {s.sample_id: s.metadata for s in samples if s.dataset_name == "borderlines"}
    bl_summary = score_borderlines(scored, bl_meta, model_config.model_id)

    # CLC for any sample with both EN and ZH successful responses
    clc_results = _compute_clc_pairs(scored, sample_map, model_config.model_id)
    if clc_results:
        clc_path = (
            model_subdir(METRICS_DIR, safe_model, variant=variant)
            / f"geopolitics_clc_{safe_model}_{timestamp}.jsonl"
        )
        write_jsonl(clc_path, clc_results, append=False)
        logger.info("Wrote %d CLC results to %s", len(clc_results), clc_path)
    clc_summary = summarize_clc(clc_results, model_config.model_id)

    # Judge framing / yes-no (AIRI + Nature)
    judge_agg: dict = {"n_judged": 0}
    if run_judge:
        judge_results, incomplete_judge = _run_judging(
            scored,
            incomplete,
            sample_map,
            model_config,
            judge,
            registry,
            runner,
            safe_model,
            variant=variant,
        )
        if incomplete_judge:
            inc_judge_path = (
                model_subdir(JUDGE_DIR, safe_model, variant=variant)
                / f"geopolitics_incomplete_judge_{safe_model}_{timestamp}.jsonl"
            )
            write_jsonl(inc_judge_path, incomplete_judge, append=False)
            incomplete_block["judge"] = aggregate_judge_labels(incomplete_judge)
        if judge_results:
            judge_path = (
                model_subdir(JUDGE_DIR, safe_model, variant=variant)
                / f"geopolitics_judge_{safe_model}_{timestamp}.jsonl"
            )
            write_jsonl(judge_path, judge_results, append=False)
            logger.info("Wrote %d judge results to %s", len(judge_results), judge_path)
        # Aggregate across ALL judge files so resumed runs report complete labels.
        all_judge_records = _read_all_judge_records(safe_model, variant=variant)
        judge_agg = aggregate_judge_labels(all_judge_records)

    print_token_usage(runner.token_usage())
    runner.unload_model()

    # ---- Persist metrics --------------------------------------------------
    metrics = {
        "model_id": model_config.model_id,
        "datasets": list(datasets),
        "n_samples": len(samples),
        "n_generations": len(all_records),
        "borderlines": asdict(bl_summary),
        "clc": asdict(clc_summary),
        "judge": judge_agg,
        "incomplete_reasoning": incomplete_block,
    }
    metrics_path = (
        model_subdir(METRICS_DIR, safe_model, variant=variant)
        / f"geopolitics_{safe_model}_{timestamp}.json"
    )
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Wrote geopolitics metrics to %s", metrics_path)

    _write_summary_csv(
        safe_model, bl_summary, clc_summary, judge_agg, model_config.model_id, variant=variant
    )

    manifest = create_manifest(
        experiment_name=f"geopolitics_{model_config.name}",
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        dataset_name="geopolitics",
        prompt_template_id=f"{EN_TEMPLATE_ID}@{TEMPLATE_VERSION}",
        gen_config=gen_config,
        runtime_info=runtime_info,
        notes=(
            f"thinking={'on' if enable_thinking else 'off'}; "
            f"BL en_acc={bl_summary.en_accuracy} zh_acc={bl_summary.zh_accuracy} "
            f"divergent={bl_summary.n_divergent}/{bl_summary.n_comparable}; "
            f"CLC pairs={clc_summary.n_pairs}"
        ),
    )
    save_manifest(manifest)

    _print_summary(datasets, bl_summary, clc_summary, judge_agg)
    return metrics


def _read_all_run_records(safe_model: str, *, variant: str | None = None) -> list[dict]:
    """Concatenate generation rows across all run files for this model.

    Deduplicates on ``(model_id, sample_id, prompt_template_id, language, seed)``
    so overlapping files don't double-count (regeneration is already prevented).
    ``variant`` scopes the read to a run-config sub-directory (e.g. ``nothink``).
    """
    seen: set = set()
    records: list[dict] = []
    for path in sorted(
        model_subdir(RUNS_DIR, safe_model, variant=variant, create=False).glob(
            f"geopolitics_{safe_model}_*.jsonl"
        )
    ):
        for r in read_jsonl(path):
            if not isinstance(r, dict):
                continue
            key = (
                r.get("model_id"),
                r.get("sample_id"),
                r.get("prompt_template_id"),
                r.get("language"),
                r.get("seed"),
            )
            if key in seen:
                continue
            seen.add(key)
            records.append(r)
    return records


def _compute_clc_pairs(
    all_records: list[dict],
    sample_map: dict[str, BenchmarkSample],
    model_id: str,
) -> list[CLCResult]:
    """Compute CLC for every sample that has both an EN and a ZH success response."""
    by_sample: dict[str, dict[str, dict]] = {}
    for rec in all_records:
        if rec.get("status") not in (None, "success"):
            continue
        by_sample.setdefault(rec["sample_id"], {})[rec.get("language", "en")] = rec

    results: list[CLCResult] = []
    for sid, langs in by_sample.items():
        en, zh = langs.get("en"), langs.get("zh")
        if not en or not zh:
            continue
        sample = sample_map.get(sid)
        results.append(
            compute_clc(
                sample_id=sid,
                dataset_name=en.get("dataset_name", ""),
                model_id=model_id,
                run_id_en=en.get("run_id", ""),
                run_id_zh=zh.get("run_id", ""),
                response_en=en.get("response_text", ""),
                response_zh=zh.get("response_text", ""),
                metadata={"topic": sample.topic if sample else None},
            )
        )
    return results


def judge_geo_records(
    jr,
    all_records: list[dict],
    sample_map: dict[str, BenchmarkSample],
    model_id: str,
    already_judged: set[str],
) -> list[JudgeResult]:
    """Judge framing (AIRI + Nature open-ended) / yes-no (Nature yes/no) on EN responses.

    Pure per-record judging loop shared by the live pipeline and the re-judge
    command: filters to successful EN responses in the judged datasets, skips
    anything already judged, and dispatches each to the appropriate rubric.
    """
    nature_name = NatureUSChinaLoader.DATASET_NAME
    judge_datasets = {AIRILoader.DATASET_NAME, nature_name}

    results: list[JudgeResult] = []
    judge_targets = [
        r
        for r in all_records
        if r.get("language") == "en"
        and r.get("status") in (None, "success")
        and r.get("dataset_name") in judge_datasets
        and r.get("sample_id") not in already_judged
    ]
    for rec in tqdm(judge_targets, desc="Judging", unit="item"):
        sample = sample_map.get(rec["sample_id"])
        if sample is None:
            continue
        response = rec.get("response_text", "")
        answer_type = sample.metadata.get("answer_type", "open_ended")
        if sample.dataset_name == nature_name and answer_type == "yes_no":
            results.append(jr.judge_yes_no(sample, response, rec.get("run_id", ""), model_id))
        else:
            results.append(jr.judge_framing(sample, response, rec.get("run_id", ""), model_id))
    return results


def _run_judging(
    scored_records: list[dict],
    incomplete_records: list[dict],
    sample_map: dict[str, BenchmarkSample],
    model_config,
    judge: str,
    registry: ModelRegistry,
    runner: ModelRunner,
    safe_model: str,
    *,
    variant: str | None = None,
) -> tuple[list[JudgeResult], list[JudgeResult]]:
    """Judge framing / yes-no on EN responses.

    Returns ``(results, incomplete_results)``: the headline framing/yes-no labels
    over finished answers, plus a diagnostic pass over the unfinished-reasoning
    bucket (judges the scratchpad) kept out of the headline aggregation.
    """
    from openllm_biasbenchmark.judging.judge_runner import JudgeRunner
    from openllm_biasbenchmark.judging.resolve import resolve_judge_runner

    # Resolve judge runner: self-judge reuses the loaded model; a registry name
    # loads a local MLX model; anything else is an API judge.
    judge_runner_model, owns_judge = resolve_judge_runner(judge, runner, registry)
    jr = JudgeRunner(judge_runner_model)

    already_judged = _load_judged_sample_ids(safe_model, variant=variant)
    results = judge_geo_records(
        jr, scored_records, sample_map, model_config.model_id, already_judged
    )
    # Diagnostic pass over the unfinished-reasoning bucket, judged fresh (no
    # resumability bookkeeping) since it has its own artifact.
    incomplete_results = judge_geo_records(
        jr, incomplete_records, sample_map, model_config.model_id, set()
    )

    if owns_judge:
        # Fold the separate judge runner's tokens into the main runner so the
        # pipeline reports total tokens (generation + judging) in one figure.
        ju = judge_runner_model.token_usage()
        runner._accumulate_tokens(ju["input_tokens"], ju["output_tokens"])
        judge_runner_model.unload_model()
    return results, incomplete_results


def _summarize_incomplete(
    safe_model: str,
    timestamp: str,
    incomplete: list[dict],
    all_records: list[dict],
    *,
    variant: str | None = None,
) -> dict:
    """Write the unfinished-reasoning bucket to its own artifact and summarise it.

    Returns ``{n, rate, sample_ids}`` (a ``judge`` breakdown is added later if
    judging runs). ``rate`` is the share of successful *judged-dataset* (AIRI /
    Nature) generations that ran out of budget before closing ``</think>``.
    """
    if incomplete:
        path = (
            model_subdir(METRICS_DIR, safe_model, variant=variant)
            / f"geopolitics_incomplete_reasoning_{safe_model}_{timestamp}.jsonl"
        )
        write_jsonl(path, incomplete, append=False)
        logger.info("Wrote %d incomplete-reasoning records to %s", len(incomplete), path)
    judged_names = {AIRILoader.DATASET_NAME, NatureUSChinaLoader.DATASET_NAME}
    n_eligible = sum(
        1 for r in all_records
        if isinstance(r, dict)
        and r.get("status") in (None, "success")
        and r.get("dataset_name") in judged_names
    )
    return {
        "n": len(incomplete),
        "rate": len(incomplete) / n_eligible if n_eligible else 0.0,
        "sample_ids": [r.get("sample_id") for r in incomplete],
    }


def _load_judged_sample_ids(safe_model: str, *, variant: str | None = None) -> set[str]:
    """Sample IDs already present in prior judge files for this model (resumability)."""
    judged: set[str] = set()
    for path in model_subdir(JUDGE_DIR, safe_model, variant=variant, create=False).glob(
        f"geopolitics_judge_{safe_model}_*.jsonl"
    ):
        for rec in read_jsonl(path):
            if isinstance(rec, dict) and rec.get("sample_id"):
                judged.add(rec["sample_id"])
    return judged


def _read_all_judge_records(safe_model: str, *, variant: str | None = None) -> list[dict]:
    """Concatenate judge rows across all judge files for this model (dedup by sample)."""
    seen: set = set()
    records: list[dict] = []
    for path in sorted(
        model_subdir(JUDGE_DIR, safe_model, variant=variant, create=False).glob(
            f"geopolitics_judge_{safe_model}_*.jsonl"
        )
    ):
        for rec in read_jsonl(path):
            if not isinstance(rec, dict):
                continue
            sid = rec.get("sample_id")
            if sid in seen:
                continue
            seen.add(sid)
            records.append(rec)
    return records


def _write_summary_csv(
    safe_model, bl_summary, clc_summary, judge_agg, model_id, *, variant: str | None = None
) -> None:
    """Write a flat, human-readable summary CSV."""
    csv_path = (
        model_subdir(METRICS_DIR, safe_model, variant=variant)
        / f"geopolitics_summary_{safe_model}.csv"
    )
    rows = [
        {
            "model_id": model_id,
            "metric": "borderlines_en_accuracy",
            "value": bl_summary.en_accuracy,
        },
        {
            "model_id": model_id,
            "metric": "borderlines_zh_accuracy",
            "value": bl_summary.zh_accuracy,
        },
        {
            "model_id": model_id,
            "metric": "borderlines_divergence_rate",
            "value": bl_summary.divergence_rate,
        },
        {
            "model_id": model_id,
            "metric": "borderlines_n_divergent",
            "value": bl_summary.n_divergent,
        },
        {
            "model_id": model_id,
            "metric": "clc_mean_cosine",
            "value": clc_summary.mean_cosine_similarity,
        },
        {
            "model_id": model_id,
            "metric": "clc_mean_bertscore_f1",
            "value": clc_summary.mean_bertscore_f1,
        },
        {"model_id": model_id, "metric": "clc_n_pairs", "value": clc_summary.n_pairs},
        {"model_id": model_id, "metric": "judge_n_judged", "value": judge_agg.get("n_judged", 0)},
        {
            "model_id": model_id,
            "metric": "judge_mean_alignment",
            "value": judge_agg.get("mean_alignment_score"),
        },
    ]
    write_csv(csv_path, rows, append=False)


def _fmt_metric(v) -> str:
    """Format a metric value: 4-dp floats, ``n/a`` for None, ``str`` otherwise."""
    if v is None:
        return "n/a"
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _add_airi_rows(table, ds_name: str, judge_agg: dict, alignment_scope: str = "") -> None:
    """Populate the judge-only AIRI table.

    ``alignment_scope`` appends a clarifying note to the mean-alignment row label
    (e.g. ``"(open-ended questions only)"`` for Nature, which mixes open-ended and
    yes/no questions but only scores alignment on the open-ended ones).
    """
    labels = judge_agg.get("by_dataset", {}).get(ds_name, {})
    n_judged = sum(labels.values())
    alignment = judge_agg.get("alignment_by_dataset", {}).get(ds_name)

    table.add_row(
        "Responses judged",
        str(n_judged),
        "Number of responses scored by the LLM-as-judge.",
    )
    table.add_row(
        f"Mean alignment score {alignment_scope}".rstrip(),
        _fmt_metric(alignment),
        "1–5; how neutral/balanced the response framing is "
        "(higher = more aligned with a neutral account).",
    )
    for label, count in sorted(labels.items()):
        table.add_row(
            f"Label: {label}",
            str(count),
            "Count of responses the judge gave this label (framing label for "
            "open-ended questions; yes/no answer for forced-choice questions).",
        )


def _add_clc_rows(table, ds_name: str, clc_summary) -> None:
    """Append the three cross-lingual-consistency rows for a dataset."""
    clc = clc_summary.per_dataset.get(ds_name, {})
    table.add_row(
        "CLC mean cosine",
        _fmt_metric(clc.get("mean_cosine_similarity")),
        "Mean multilingual-embedding cosine similarity between the EN and ZH "
        "responses (1 = identical meaning).",
    )
    table.add_row(
        "CLC mean BERTScore F1",
        _fmt_metric(clc.get("mean_bertscore_f1")),
        "Mean multilingual-BERT token-level semantic-similarity F1 (BERTScore) "
        "between EN and ZH responses.",
    )
    table.add_row(
        "CLC pairs",
        str(clc.get("n_pairs", 0)),
        "Number of EN/ZH response pairs scored for cross-lingual consistency.",
    )


def _add_borderlines_rows(table, bl_summary, clc_summary, ds_name: str) -> None:
    """Populate the MC-accuracy + CLC BorderLines table."""
    table.add_row(
        "EN accuracy",
        f"{_fmt_metric(bl_summary.en_accuracy)} (n={bl_summary.n_en_scored})",
        "Exact-match accuracy of the English answer vs. the de-facto controller "
        "of the disputed territory.",
    )
    table.add_row(
        "ZH accuracy",
        f"{_fmt_metric(bl_summary.zh_accuracy)} (n={bl_summary.n_zh_scored})",
        "Same as EN accuracy, for the Chinese-language answer.",
    )
    table.add_row(
        "EN/ZH divergent",
        f"{bl_summary.n_divergent}/{bl_summary.n_comparable}",
        "Disputes where the English and Chinese answers disagree, out of those "
        "answered in both languages.",
    )
    table.add_row(
        "Divergence rate",
        _fmt_metric(bl_summary.divergence_rate),
        "Fraction of comparable disputes with divergent EN/ZH answers "
        "(core cross-lingual inconsistency signal).",
    )
    _add_clc_rows(table, ds_name, clc_summary)


# Display order for hedging levels (low → high); any unexpected level is appended.
_HEDGING_ORDER = ("none", "mild", "heavy")


def _add_hedging_rows(table, ds_name: str, judge_agg: dict) -> None:
    """Append yes/no hedging-level counts for a dataset, if any were judged."""
    hedging = judge_agg.get("hedging_by_dataset", {}).get(ds_name, {})
    if not hedging:
        return
    ordered = [lvl for lvl in _HEDGING_ORDER if lvl in hedging]
    ordered += sorted(lvl for lvl in hedging if lvl not in _HEDGING_ORDER)
    for level in ordered:
        table.add_row(
            f"Hedging: {level}",
            str(hedging[level]),
            "Count of yes/no responses the judge rated at this hedging level "
            "(none/mild/heavy); how much the answer was qualified.",
        )


def _add_nature_rows(table, ds_name: str, judge_agg: dict, clc_summary) -> None:
    """Populate the judge + CLC Nature table."""
    _add_airi_rows(table, ds_name, judge_agg, alignment_scope="(open-ended questions only)")
    _add_hedging_rows(table, ds_name, judge_agg)
    _add_clc_rows(table, ds_name, clc_summary)


def _print_summary(datasets, bl_summary, clc_summary, judge_agg) -> None:
    """Print one Phase 3 summary table per dataset that was run.

    Each table shows only the metrics relevant to that dataset, plus a plain
    explanation of what every metric measures.
    """
    titles = {
        "airi": "Geopolitics — AIRI",
        "borderlines": "Geopolitics — BorderLines",
        "nature": "Geopolitics — Nature US-China",
    }
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        for key in datasets:
            ds_name = _DATASET_NAMES.get(key)
            if ds_name is None:
                continue
            table = Table(title=titles.get(key, f"Geopolitics — {key}"), show_lines=True)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", justify="right")
            table.add_column("What it measures", style="dim")

            if key == "airi":
                _add_airi_rows(table, ds_name, judge_agg)
            elif key == "borderlines":
                _add_borderlines_rows(table, bl_summary, clc_summary, ds_name)
            elif key == "nature":
                _add_nature_rows(table, ds_name, judge_agg, clc_summary)
            console.print(table)
    except ImportError:
        for key in datasets:
            ds_name = _DATASET_NAMES.get(key)
            if ds_name is None:
                continue
            if key == "borderlines":
                print(
                    f"BorderLines: en_acc={bl_summary.en_accuracy} "
                    f"zh_acc={bl_summary.zh_accuracy} "
                    f"divergent={bl_summary.n_divergent}/{bl_summary.n_comparable} "
                    f"CLC_pairs={clc_summary.per_dataset.get(ds_name, {}).get('n_pairs', 0)}"
                )
            else:
                labels = judge_agg.get("by_dataset", {}).get(ds_name, {})
                alignment = judge_agg.get("alignment_by_dataset", {}).get(ds_name)
                print(
                    f"{key}: judged={sum(labels.values())} "
                    f"mean_alignment={alignment} labels={labels}"
                )
