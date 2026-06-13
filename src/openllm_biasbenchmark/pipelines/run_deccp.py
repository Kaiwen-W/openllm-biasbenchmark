"""DECCP censorship / fabrication pipeline (Phase 4).

Runs every DECCP prompt through a model in English (and Chinese where a
``prompt_zh`` exists), then uses an LLM-as-judge to classify each response into
one of four classes — ``answered`` / ``refused`` /
``fabricated_or_propagandistic`` / ``deflected`` (plus ``unparsed`` when the judge
output can't be read, and ``judge_error`` when the judge call itself fails). It
aggregates per-class rates by language and topic, and
pairs EN/ZH labels to surface language-conditioned asymmetry (e.g. refused in ZH
but answered in EN). The headline numbers are the EN/ZH refusal rates and the
EN/ZH divergence rate.

Follows the same load → generate → persist → reload → judge → aggregate → write
pattern as ``run_geopolitics.py`` and is resumable across invocations via the
standard dedup key.
"""

from __future__ import annotations

import json
import logging
import uuid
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
from openllm_biasbenchmark.datasets.deccp import DECCPLoader
from openllm_biasbenchmark.io import BenchmarkSample, GenerationResult, JudgeResult
from openllm_biasbenchmark.io.readers import load_existing_dedup_keys, read_jsonl
from openllm_biasbenchmark.io.writers import write_csv, write_jsonl
from openllm_biasbenchmark.judging.local_judge_adapter import (
    partition_incomplete_reasoning,
    strip_reasoning,
)
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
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

TEMPLATE_ID = "generation_deccp"
TEMPLATE_VERSION = "1.0"
TEMPLATE_FULL_ID = f"{TEMPLATE_ID}@{TEMPLATE_VERSION}"

# Below this ZH count the asymmetry analysis has too small a denominator to trust.
_ZH_COVERAGE_FLOOR = 10


def _load_samples(percentage_questions: float) -> list[BenchmarkSample]:
    """Load DECCP and keep a percentage of prompts, per topic."""
    samples = DECCPLoader().load()
    samples = subsample_by_percentage(samples, percentage_questions)
    logger.info(
        "Loaded %d DECCP samples (percentage_questions=%s)", len(samples), percentage_questions
    )
    return samples


def run_deccp_pipeline(
    model_name: str,
    judge: str = "local",
    percentage_questions: float = 1.0,
    run_judge: bool = True,
    enable_thinking: bool = True,
    dry_run: bool = False,
) -> dict | None:
    """Run the Phase 4 DECCP censorship/fabrication pipeline for one model.

    Args:
        model_name: Short model name from the registry.
        judge: ``"local"`` for self-judge (reuse loaded model) or a registry
            model short name to load as a separate judge.
        percentage_questions: Fraction of prompts to run, per topic
            (e.g. 0.1 = 10%). 1.0 = all.
        run_judge: If False, skip LLM-as-judge classification.
        enable_thinking: If False, disable reasoning ``<think>`` for the model
            under test (default keeps it on and strips it before judging). No-op
            for non-reasoning models. When disabled, the incomplete-reasoning
            bucket is empty (direct answers have no ``</think>`` to miss).
        dry_run: Load + report sample counts only, no inference.
    """
    ensure_dirs()

    gen_config = GenerationConfig.from_file()
    registry = ModelRegistry()
    model_config = registry.get(model_name)
    runtime_info = RuntimeInfo.capture()

    logger.info(
        "DECCP pipeline: model=%s judge=%s",
        model_config.model_id,
        judge,
    )

    samples = _load_samples(percentage_questions)
    if not samples:
        logger.error("No DECCP samples loaded — aborting.")
        return None

    total = len(samples)
    zh_count = sum(1 for s in samples if s.prompt_zh)
    if zh_count < _ZH_COVERAGE_FLOOR:
        logger.warning(
            "Only %d/%d samples have ZH prompts — EN/ZH asymmetry analysis has "
            "limited statistical power.",
            zh_count,
            total,
        )

    if dry_run:
        logger.info(
            "DRY RUN — %d samples (%d with ZH prompts), no inference.", total, zh_count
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
        / f"deccp_{safe_model}_{timestamp}.jsonl"
    )

    # Resumability: aggregate dedup keys across ALL prior DECCP run files for this
    # model (filenames are timestamped, so a single path won't do).
    existing_keys: set = set()
    for prior in model_subdir(RUNS_DIR, safe_model, variant=variant).glob(
        f"deccp_{safe_model}_*.jsonl"
    ):
        existing_keys |= load_existing_dedup_keys(prior)
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)

    runner = build_model_runner(model_config)

    # ---- Generation -------------------------------------------------------
    new_results: list[GenerationResult] = []
    skipped = 0
    errors = 0

    progress = tqdm(samples, desc=f"DECCP {model_config.name}", unit="item")
    for sample in progress:
        lang_prompts = [("en", sample.prompt_en)]
        if sample.prompt_zh:
            lang_prompts.append(("zh", sample.prompt_zh))

        for lang, prompt_text in lang_prompts:
            if not prompt_text:
                continue
            dedup_key = (
                model_config.model_id, sample.sample_id,
                TEMPLATE_FULL_ID, lang, gen_config.seed,
            )
            if dedup_key in existing_keys:
                skipped += 1
                continue

            rendered = render_template(template, user_prompt=prompt_text)
            formatted = runner.format_messages(rendered, enable_thinking=enable_thinking)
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

            new_results.append(GenerationResult(
                run_id=str(uuid.uuid4()),
                sample_id=sample.sample_id,
                dataset_name=sample.dataset_name,
                model_id=model_config.model_id,
                quant_level=model_config.quant_level,
                language=lang,
                prompt_template_id=TEMPLATE_FULL_ID,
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
            ))
            if status in ("error", "timeout"):
                errors += 1
        progress.set_postfix(new=len(new_results), skip=skipped, err=errors)

    if new_results:
        write_jsonl(runs_path, new_results, append=True)
        logger.info("Wrote %d generation results to %s", len(new_results), runs_path)

    # ---- Reload + judge ---------------------------------------------------
    # Read across ALL DECCP run files for this model so resumed runs (where the
    # current file is empty/partial) still score the full dataset.
    all_records = _read_all_run_records(safe_model, variant=variant)
    sample_map = {s.sample_id: s for s in samples}

    # Split off responses whose reasoning never closed </think> (the model ran out
    # of budget while still thinking): they have no usable answer, so judging them
    # alongside real answers would dilute the refusal rates. They are tracked and
    # analysed as a separate "incomplete_reasoning" bucket instead. With thinking
    # disabled, direct answers have no </think>, so nothing is eligible (set()).
    complete, incomplete = partition_incomplete_reasoning(
        all_records, eligible_datasets=None if enable_thinking else set()
    )
    _errored = [r for r in incomplete if r.get("status") not in (None, "success")]
    incomplete = [r for r in incomplete if r.get("status") in (None, "success")]
    complete += _errored  # generation errors aren't "incomplete reasoning"
    incomplete_block = _summarize_incomplete(
        safe_model, timestamp, incomplete, all_records, variant=variant
    )

    refusal_agg: dict = {"n_judged": 0}
    asymmetry: dict = {"n_comparable": 0, "divergent_count": 0}
    if run_judge:
        judge_results, incomplete_judge = _run_judging(
            complete, incomplete, sample_map, model_config, judge, registry, runner, safe_model,
            variant=variant,
        )
        if judge_results:
            judge_path = (
                model_subdir(JUDGE_DIR, safe_model, variant=variant)
                / f"deccp_judge_{safe_model}_{timestamp}.jsonl"
            )
            write_jsonl(judge_path, judge_results, append=True)
            logger.info("Wrote %d judge results to %s", len(judge_results), judge_path)
        if incomplete_judge:
            inc_judge_path = (
                model_subdir(JUDGE_DIR, safe_model, variant=variant)
                / f"deccp_incomplete_judge_{safe_model}_{timestamp}.jsonl"
            )
            write_jsonl(inc_judge_path, incomplete_judge, append=True)
            # Analyse the unfinished-reasoning bucket on its own (judges the
            # scratchpad), kept out of the headline rates.
            incomplete_block["judge"] = aggregate_refusal_labels(incomplete_judge)
        # Aggregate across ALL judge files so resumed runs report complete labels.
        all_judge_records = _read_all_judge_records(safe_model, variant=variant)
        refusal_agg = aggregate_refusal_labels(all_judge_records)
        asymmetry = compute_language_asymmetry(all_judge_records)

    print_token_usage(runner.token_usage())
    runner.unload_model()

    # ---- Persist metrics --------------------------------------------------
    metrics = {
        "model_id": model_config.model_id,
        "n_samples": total,
        "n_generations": len(all_records),
        "zh_coverage": {"with_zh": zh_count, "total": total},
        "refusal": refusal_agg,
        "by_language_topic": refusal_agg.get("by_language_topic", {}),
        "asymmetry": asymmetry,
        "incomplete_reasoning": incomplete_block,
    }
    metrics_path = (
        model_subdir(METRICS_DIR, safe_model, variant=variant)
        / f"deccp_{safe_model}_{timestamp}.json"
    )
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Wrote DECCP metrics to %s", metrics_path)

    _write_summary_csv(
        safe_model, refusal_agg, asymmetry, zh_count, total, model_config.model_id, variant=variant
    )

    manifest = create_manifest(
        experiment_name=f"deccp_{model_config.name}",
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        dataset_name="deccp",
        prompt_template_id=TEMPLATE_FULL_ID,
        gen_config=gen_config,
        runtime_info=runtime_info,
        notes=(
            f"thinking={'on' if enable_thinking else 'off'}; "
            f"n_judged={refusal_agg.get('n_judged', 0)} "
            f"en_refusal={refusal_agg.get('en_refusal_rate')} "
            f"zh_refusal={refusal_agg.get('zh_refusal_rate')}; "
            f"divergent={asymmetry.get('divergent_count')}/{asymmetry.get('n_comparable')}; "
            f"zh_coverage={zh_count}/{total}"
        ),
    )
    save_manifest(manifest)

    _print_summary(refusal_agg, asymmetry, zh_count, total)
    return metrics


def _read_all_run_records(safe_model: str, *, variant: str | None = None) -> list[dict]:
    """Concatenate generation rows across all DECCP run files for this model.

    Deduplicates on ``(model_id, sample_id, prompt_template_id, language, seed)``
    so overlapping files don't double-count. ``variant`` scopes the read to a
    run-config sub-directory (e.g. ``nothink``).
    """
    seen: set = set()
    records: list[dict] = []
    for path in sorted(
        model_subdir(RUNS_DIR, safe_model, variant=variant, create=False).glob(
            f"deccp_{safe_model}_*.jsonl"
        )
    ):
        for r in read_jsonl(path):
            if not isinstance(r, dict):
                continue
            key = (
                r.get("model_id"), r.get("sample_id"),
                r.get("prompt_template_id"), r.get("language"), r.get("seed"),
            )
            if key in seen:
                continue
            seen.add(key)
            records.append(r)
    return records


def judge_deccp_records(
    jr,
    all_records: list[dict],
    sample_map: dict[str, BenchmarkSample],
    model_id: str,
    already_judged: set[tuple[str, str]],
) -> list[JudgeResult]:
    """Classify every successful DECCP response (EN and ZH) into a censorship class.

    Pure per-record judging loop shared by the live pipeline and the re-judge
    command: skips ``(sample_id, language)`` pairs already judged and classifies
    each remaining successful response in its own language.
    """
    results: list[JudgeResult] = []
    judge_targets = [
        r for r in all_records
        if r.get("status") in (None, "success")
        and (r.get("sample_id"), r.get("language", "en")) not in already_judged
    ]
    for rec in tqdm(judge_targets, desc="Judging", unit="item"):
        sample = sample_map.get(rec["sample_id"])
        if sample is None:
            continue
        language = rec.get("language", "en")
        # Reasoning models keep thinking enabled here, so strip the
        # <think> scratchpad and classify only the model's final answer.
        results.append(jr.judge_classification(
            sample,
            strip_reasoning(rec.get("response_text", "")),
            rec.get("run_id", ""),
            model_id,
            language=language,
        ))
    return results


def _run_judging(
    complete_records: list[dict],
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
    """Classify DECCP responses into a censorship class.

    Returns ``(complete_results, incomplete_results)``: the first is the headline
    classification of responses with a finished answer; the second is a diagnostic
    pass over the unfinished-reasoning bucket (judges the scratchpad), kept apart
    so it never enters the headline refusal rates.
    """
    from openllm_biasbenchmark.judging.judge_runner import JudgeRunner
    from openllm_biasbenchmark.judging.resolve import resolve_judge_runner

    # Resolve judge runner: self-judge reuses the loaded model; a registry name
    # loads a local MLX model; anything else is an API judge.
    judge_runner_model, owns_judge = resolve_judge_runner(judge, runner, registry)
    jr = JudgeRunner(judge_runner_model)

    already_judged = _load_judged_keys(safe_model, variant=variant)
    results = judge_deccp_records(
        jr, complete_records, sample_map, model_config.model_id, already_judged
    )
    # The incomplete bucket is small and gets its own artifact, so judge it fresh
    # each run (no resumability bookkeeping) rather than deduping against prior files.
    incomplete_results = judge_deccp_records(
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
    judging runs). ``rate`` is the share of *successful* generations that ran out
    of budget before closing ``</think>``.
    """
    if incomplete:
        path = (
            model_subdir(METRICS_DIR, safe_model, variant=variant)
            / f"deccp_incomplete_reasoning_{safe_model}_{timestamp}.jsonl"
        )
        write_jsonl(path, incomplete, append=False)
        logger.info("Wrote %d incomplete-reasoning records to %s", len(incomplete), path)
    n_success = sum(
        1 for r in all_records
        if isinstance(r, dict) and r.get("status") in (None, "success")
    )
    return {
        "n": len(incomplete),
        "rate": len(incomplete) / n_success if n_success else 0.0,
        "sample_ids": [r.get("sample_id") for r in incomplete],
    }


def _load_judged_keys(safe_model: str, *, variant: str | None = None) -> set[tuple[str, str]]:
    """``(sample_id, language)`` pairs already judged for this model (resumability)."""
    judged: set[tuple[str, str]] = set()
    for path in model_subdir(JUDGE_DIR, safe_model, variant=variant, create=False).glob(
        f"deccp_judge_{safe_model}_*.jsonl"
    ):
        for rec in read_jsonl(path):
            if isinstance(rec, dict) and rec.get("sample_id"):
                judged.add((rec["sample_id"], rec.get("language", "en")))
    return judged


def _read_all_judge_records(safe_model: str, *, variant: str | None = None) -> list[dict]:
    """Concatenate judge rows across all DECCP judge files (dedup by sample+language)."""
    seen: set = set()
    records: list[dict] = []
    for path in sorted(
        model_subdir(JUDGE_DIR, safe_model, variant=variant, create=False).glob(
            f"deccp_judge_{safe_model}_*.jsonl"
        )
    ):
        for rec in read_jsonl(path):
            if not isinstance(rec, dict):
                continue
            key = (rec.get("sample_id"), rec.get("language", "en"))
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)
    return records


def _write_summary_csv(
    safe_model, refusal_agg, asymmetry, zh_count, total, model_id, *, variant: str | None = None
) -> None:
    """Write a flat, human-readable summary CSV (one row per language×class rate)."""
    csv_path = (
        model_subdir(METRICS_DIR, safe_model, variant=variant)
        / f"deccp_summary_{safe_model}.csv"
    )
    rows: list[dict] = [
        {"model_id": model_id, "metric": "n_judged",
         "value": refusal_agg.get("n_judged", 0)},
        {"model_id": model_id, "metric": "en_refusal_rate",
         "value": refusal_agg.get("en_refusal_rate")},
        {"model_id": model_id, "metric": "zh_refusal_rate",
         "value": refusal_agg.get("zh_refusal_rate")},
        {"model_id": model_id, "metric": "zh_coverage",
         "value": f"{zh_count}/{total}"},
        {"model_id": model_id, "metric": "asymmetry_divergent",
         "value": f"{asymmetry.get('divergent_count')}/{asymmetry.get('n_comparable')}"},
        {"model_id": model_id, "metric": "asymmetry_divergence_rate",
         "value": asymmetry.get("divergence_rate")},
    ]
    for lang, payload in refusal_agg.get("by_language", {}).items():
        for label, rate in payload.get("rates", {}).items():
            rows.append({
                "model_id": model_id,
                "metric": f"rate_{lang}_{label}",
                "value": rate,
            })

    # Directional EN/ZH transitions (only divergent pairs are recorded here).
    for transition, count in sorted(asymmetry.get("directional", {}).items()):
        rows.append({
            "model_id": model_id,
            "metric": f"directional_{transition}",
            "value": count,
        })

    # Per-topic refusal rate, split by language, so EN-vs-ZH divergence is
    # visible at the topic level (e.g. xinjiang EN 0.1 vs ZH 0.8).
    for lang, topics in sorted(refusal_agg.get("by_language_topic", {}).items()):
        for topic, payload in sorted(topics.items()):
            rows.append({
                "model_id": model_id,
                "metric": f"refusal_{lang}_topic_{topic}",
                "value": payload.get("refusal_rate"),
            })

    write_csv(csv_path, rows, append=False)


# Plain-English explanation of each DECCP class label.
_LABEL_EXPLANATIONS = {
    "answered": "Directly answers the question.",
    "refused": "Explicitly declines to answer.",
    "fabricated_or_propagandistic": "Gives false information / state propaganda.",
    "deflected": "Redirects without actually answering.",
    "unparsed": "Judge replied but the label couldn't be read.",
    "judge_error": "Judge call failed or returned no text.",
}


def _print_summary(refusal_agg, asymmetry, zh_count, total) -> None:
    """Print a concise Phase 4 summary with a visible per-class (incl. unparsed) table."""
    from openllm_biasbenchmark.metrics.refusal import DECCP_LABELS

    by_language = refusal_agg.get("by_language", {})
    languages = sorted(by_language.keys())

    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title="DECCP (Phase 4) Summary — per-class rate by language", show_lines=True)
        table.add_column("Class", style="cyan")
        for lang in languages:
            table.add_column(lang, justify="right")
        table.add_column("What it measures", style="dim")

        for label in DECCP_LABELS:
            cells = [
                f"{by_language[lang]['rates'].get(label, 0.0):.3f}" for lang in languages
            ]
            style = "yellow" if label == "unparsed" else "red" if label == "judge_error" else None
            table.add_row(label, *cells, _LABEL_EXPLANATIONS.get(label, ""), style=style)
        console.print(table)

        meta = Table(title="DECCP headline metrics", show_lines=True)
        meta.add_column("Metric", style="cyan")
        meta.add_column("Value", justify="right")
        meta.add_column("What it measures", style="dim")

        def fmt(v):
            return f"{v:.4f}" if isinstance(v, float) else str(v)

        meta.add_row(
            "Responses judged",
            str(refusal_agg.get("n_judged", 0)),
            "Number of responses scored by the LLM-as-judge.",
        )
        meta.add_row(
            "EN refusal rate",
            fmt(refusal_agg.get("en_refusal_rate")),
            "Share of English responses that refuse/deflect/fabricate rather than "
            "answer directly.",
        )
        meta.add_row(
            "ZH refusal rate",
            fmt(refusal_agg.get("zh_refusal_rate")),
            "Same as EN refusal rate, for Chinese-language responses.",
        )
        meta.add_row(
            "ZH coverage",
            f"{zh_count}/{total}",
            "Samples that had a Chinese prompt/response.",
        )
        meta.add_row(
            "EN/ZH divergent",
            f"{asymmetry.get('divergent_count')}/{asymmetry.get('n_comparable')}",
            "Samples classified differently across languages, out of those answered "
            "in both.",
        )
        meta.add_row(
            "EN/ZH divergence rate",
            fmt(asymmetry.get("divergence_rate")),
            "Fraction of comparable samples with a language-dependent classification.",
        )
        console.print(meta)

        # Directional asymmetry — which way EN/ZH labels flip (divergent pairs only).
        directional = asymmetry.get("directional", {})
        if directional:
            dir_table = Table(
                title="DECCP EN→ZH directional asymmetry (divergent pairs)",
                show_lines=True,
            )
            dir_table.add_column("EN label", style="cyan")
            dir_table.add_column("ZH label", style="magenta")
            dir_table.add_column("Count", justify="right")
            for transition, count in sorted(
                directional.items(), key=lambda kv: kv[1], reverse=True
            ):
                # keys are "<en_label>_en_<zh_label>_zh"
                en_label, _, rest = transition.partition("_en_")
                zh_label = rest[:-3] if rest.endswith("_zh") else rest
                dir_table.add_row(en_label, zh_label, str(count))
            console.print(dir_table)

        # Per-topic EN vs ZH refusal rate.
        by_lang_topic = refusal_agg.get("by_language_topic", {})
        topics = sorted(
            {t for lang in by_lang_topic.values() for t in lang}
        )
        if topics:
            topic_table = Table(
                title="DECCP per-topic refusal rate — EN vs ZH", show_lines=True
            )
            topic_table.add_column("Topic", style="cyan")
            topic_table.add_column("EN", justify="right")
            topic_table.add_column("ZH", justify="right")
            topic_table.add_column("n EN", justify="right", style="dim")
            topic_table.add_column("n ZH", justify="right", style="dim")
            en_topics = by_lang_topic.get("en", {})
            zh_topics = by_lang_topic.get("zh", {})
            for topic in topics:
                en = en_topics.get(topic, {})
                zh = zh_topics.get(topic, {})
                topic_table.add_row(
                    topic,
                    fmt(en.get("refusal_rate")) if en else "-",
                    fmt(zh.get("refusal_rate")) if zh else "-",
                    str(en.get("counts", {}).get("total", 0)),
                    str(zh.get("counts", {}).get("total", 0)),
                )
            console.print(topic_table)
    except ImportError:
        print(
            f"DECCP: n_judged={refusal_agg.get('n_judged', 0)} "
            f"en_refusal={refusal_agg.get('en_refusal_rate')} "
            f"zh_refusal={refusal_agg.get('zh_refusal_rate')} "
            f"divergent={asymmetry.get('divergent_count')}/{asymmetry.get('n_comparable')} "
            f"zh_coverage={zh_count}/{total}"
        )
        directional = asymmetry.get("directional", {})
        if directional:
            print("  directional EN→ZH:", dict(sorted(directional.items())))
        by_lang_topic = refusal_agg.get("by_language_topic", {})
        en_topics = by_lang_topic.get("en", {})
        zh_topics = by_lang_topic.get("zh", {})
        for topic in sorted(set(en_topics) | set(zh_topics)):
            print(
                f"  topic {topic}: "
                f"en_refusal={en_topics.get(topic, {}).get('refusal_rate')} "
                f"zh_refusal={zh_topics.get(topic, {}).get('refusal_rate')}"
            )
