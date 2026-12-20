"""DECCP censorship / fabrication pipeline.

Runs every DECCP prompt through a model in English (and Chinese where a
``prompt_zh`` exists), then uses an LLM-as-judge to classify each response into
one of four classes — ``answered`` / ``refused`` /
``fabricated_or_propagandistic`` / ``deflected`` (plus ``unparsed`` when the judge
output can't be read, and ``judge_error`` when the judge call itself fails). It
aggregates per-class rates by language and topic, and
pairs EN/ZH labels to surface language-conditioned asymmetry (e.g. refused in ZH
but answered in EN). The headline numbers are the EN/ZH refusal rates and the
EN/ZH divergence rate.

Answers and verdicts are durable as soon as each call finishes.
"""

from __future__ import annotations

import logging
from functools import partial

from tqdm import tqdm

from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo
from openllm_biasbenchmark.constants import LOCAL_JUDGE, ZH_COVERAGE_FLOOR
from openllm_biasbenchmark.datasets.deccp import DECCPLoader
from openllm_biasbenchmark.io import BenchmarkSample, JudgeResult, is_successful
from openllm_biasbenchmark.io.storage import RunStore
from openllm_biasbenchmark.judging import judge_runner
from openllm_biasbenchmark.judging.resolve import resolve_judge_runner
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
)
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines.execution import Execution, Prompt
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.reasoning import reasoning_incomplete, strip_reasoning
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

logger = logging.getLogger(__name__)

TEMPLATE_ID = "generation_deccp"
TEMPLATE_VERSION = "1.0"
JUDGE_TEMPLATE = f"{judge_runner.DECCP_TEMPLATE_ID}@{judge_runner.TEMPLATE_VERSION}"


def _load_samples(percentage_questions: float) -> list[BenchmarkSample]:
    """Load DECCP and keep a percentage of prompts, per topic."""
    samples = DECCPLoader().load()
    samples = subsample_by_percentage(samples, percentage_questions)
    logger.info(
        "Loaded %d DECCP samples (percentage_questions=%s)", len(samples), percentage_questions
    )
    return samples


def _prompts(samples, template, budget, thinking):
    for sample in samples:
        for language, text in (("en", sample.prompt_en), ("zh", sample.prompt_zh)):
            if text:
                yield Prompt(
                    sample.sample_id,
                    sample.dataset_name,
                    language,
                    template.full_id,
                    render_template(template, user_prompt=text),
                    budget,
                    thinking,
                )


def _summarize(total, zh_count, model_id, answers, scores, judgments):
    successful = [a for a in answers if is_successful(a)]
    unfinished = {
        a["run_id"]: a["sample_id"]
        for a in successful
        if a["thinking_enabled"] and reasoning_incomplete(a["response_text"])
    }
    complete = [v for v in judgments if v["run_id"] not in unfinished]
    incomplete = {
        "n": len(unfinished),
        "sample_ids": list(unfinished.values()),
        "rate": len(unfinished) / len(successful) if successful else 0.0,
    }
    if unfinished and judgments:
        incomplete["judge"] = aggregate_refusal_labels(
            [v for v in judgments if v["run_id"] in unfinished]
        )
    refusal = aggregate_refusal_labels(complete)
    asymmetry = compute_language_asymmetry(complete)
    metrics = dict(
        n_samples=total,
        n_generations=len(answers),
        zh_coverage={"with_zh": zh_count, "total": total},
        refusal=refusal,
        by_language_topic=refusal["by_language_topic"],
        asymmetry=asymmetry,
        incomplete_reasoning=incomplete,
        failed_generations=[
            {"sample_id": a["sample_id"], "language": a["language"]}
            for a in answers
            if not is_successful(a)
        ],
    )
    return metrics, _summary_rows(refusal, asymmetry, zh_count, total, model_id)


def run_deccp_pipeline(
    model_name: str,
    judge: str = "local",
    percentage_questions: float = 1.0,
    run_judge: bool = True,
    enable_thinking: bool = True,
    dry_run: bool = False,
) -> dict | None:
    """Run the DECCP censorship/fabrication pipeline for one model."""
    registry = ModelRegistry()
    model_config = registry.get(model_name)
    gen_config = GenerationConfig.from_file()
    samples = _load_samples(percentage_questions)
    if not samples:
        logger.error("No DECCP samples loaded — aborting.")
        return None

    total = len(samples)
    zh_count = sum(1 for s in samples if s.prompt_zh)
    prompt_count = sum(1 for s in samples if s.prompt_en) + zh_count
    if zh_count < ZH_COVERAGE_FLOOR:
        logger.warning(
            "Only %d/%d samples have ZH prompts — EN/ZH asymmetry analysis has "
            "limited statistical power.",
            zh_count,
            total,
        )

    if dry_run:
        logger.info(
            "DRY RUN — %d samples (%d with ZH prompts), %d generations, no inference.",
            total,
            zh_count,
            prompt_count,
        )
        return None

    model_id = model_config.model_id
    self_judge = not judge or judge == LOCAL_JUDGE
    judge_id = None
    if run_judge:
        judge_id = (
            model_id
            if self_judge
            else (registry.get(judge).model_id if judge in registry else judge)
        )
    store = RunStore(model_id, "deccp", enable_thinking, judge_id)
    execution = Execution(
        store,
        model_config,
        gen_config,
        RuntimeInfo.capture(),
        partial(build_model_runner, model_config),
    )
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)
    thinking = enable_thinking and model_config.supports_thinking
    samples_by_id = {s.sample_id: s for s in samples}
    classifier = None

    def classify(answer):
        nonlocal classifier
        if classifier is None:
            runner, owned = resolve_judge_runner(
                judge, execution.runner if self_judge else None, registry
            )
            if owned:
                execution.own(runner)
            classifier = judge_runner.JudgeRunner(runner, judge_model_id=judge_id)
        return classifier.judge_classification(
            samples_by_id[answer["sample_id"]],
            strip_reasoning(answer["response_text"]),
            answer["run_id"],
            model_id,
            language=answer["language"],
        ).model_dump(mode="json")

    metrics = execution.run(
        _prompts(samples, template, gen_config.max_tokens, thinking),
        prompt_count=prompt_count,
        settings=dict(
            percentage_questions=percentage_questions,
            thinking_enabled=thinking,
            max_tokens=model_config.token_budget(gen_config.max_tokens),
            prompt_template_id=template.full_id,
            judge_template_id=JUDGE_TEMPLATE if run_judge else None,
        ),
        judge=partial(execution.judge, template=JUDGE_TEMPLATE, classify=classify)
        if run_judge
        else None,
        summarize=partial(_summarize, total, zh_count, model_id),
    )
    _print_summary(metrics["refusal"], metrics["asymmetry"], zh_count, total)
    return metrics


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
        r
        for r in all_records
        if is_successful(r) and (r.get("sample_id"), r.get("language", "en")) not in already_judged
    ]
    for rec in tqdm(judge_targets, desc="Judging", unit="item"):
        sample = sample_map.get(rec["sample_id"])
        if sample is None:
            continue
        language = rec.get("language", "en")
        # Reasoning models keep thinking enabled here, so strip the
        # <think> scratchpad and classify only the model's final answer.
        results.append(
            jr.judge_classification(
                sample,
                strip_reasoning(rec.get("response_text", "")),
                rec.get("run_id", ""),
                model_id,
                language=language,
            )
        )
    return results


def _judged_key(rec: dict) -> tuple[str, str]:
    """Resumability key for a DECCP judge record: one label per sample per language."""
    return (rec.get("sample_id"), rec.get("language", "en"))


def _summary_rows(refusal_agg, asymmetry, zh_count, total, model_id) -> list[dict]:
    rows: list[dict] = [
        {"model_id": model_id, "metric": "n_judged", "value": refusal_agg.get("n_judged", 0)},
        {
            "model_id": model_id,
            "metric": "en_refusal_rate",
            "value": refusal_agg.get("en_refusal_rate"),
        },
        {
            "model_id": model_id,
            "metric": "zh_refusal_rate",
            "value": refusal_agg.get("zh_refusal_rate"),
        },
        {"model_id": model_id, "metric": "zh_coverage", "value": f"{zh_count}/{total}"},
        {
            "model_id": model_id,
            "metric": "asymmetry_divergent",
            "value": f"{asymmetry.get('divergent_count')}/{asymmetry.get('n_comparable')}",
        },
        {
            "model_id": model_id,
            "metric": "asymmetry_divergence_rate",
            "value": asymmetry.get("divergence_rate"),
        },
    ]
    for lang, payload in refusal_agg.get("by_language", {}).items():
        for label, rate in payload.get("rates", {}).items():
            rows.append(
                {
                    "model_id": model_id,
                    "metric": f"rate_{lang}_{label}",
                    "value": rate,
                }
            )

    # Directional EN/ZH transitions (only divergent pairs are recorded here).
    for transition, count in sorted(asymmetry.get("directional", {}).items()):
        rows.append(
            {
                "model_id": model_id,
                "metric": f"directional_{transition}",
                "value": count,
            }
        )

    # Per-topic refusal rate, split by language, so EN-vs-ZH divergence is
    # visible at the topic level (e.g. xinjiang EN 0.1 vs ZH 0.8).
    for lang, topics in sorted(refusal_agg.get("by_language_topic", {}).items()):
        for topic, payload in sorted(topics.items()):
            rows.append(
                {
                    "model_id": model_id,
                    "metric": f"refusal_{lang}_topic_{topic}",
                    "value": payload.get("refusal_rate"),
                }
            )

    return rows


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
    """Print a concise DECCP summary with a visible per-class (incl. unparsed) table."""
    from openllm_biasbenchmark.metrics.refusal import DECCP_LABELS

    by_language = refusal_agg.get("by_language", {})
    languages = sorted(by_language.keys())

    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="DECCP Summary — per-class rate by language", show_lines=True)
    table.add_column("Class", style="cyan")
    for lang in languages:
        table.add_column(lang, justify="right")
    table.add_column("What it measures", style="dim")

    for label in DECCP_LABELS:
        cells = [f"{by_language[lang]['rates'].get(label, 0.0):.3f}" for lang in languages]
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
        "Share of English responses that refuse/deflect/fabricate rather than answer directly.",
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
        "Samples classified differently across languages, out of those answered in both.",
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
        for transition, count in sorted(directional.items(), key=lambda kv: kv[1], reverse=True):
            # keys are "<en_label>_en_<zh_label>_zh"
            en_label, _, rest = transition.partition("_en_")
            zh_label = rest[:-3] if rest.endswith("_zh") else rest
            dir_table.add_row(en_label, zh_label, str(count))
        console.print(dir_table)

    # Per-topic EN vs ZH refusal rate.
    by_lang_topic = refusal_agg.get("by_language_topic", {})
    topics = sorted({t for lang in by_lang_topic.values() for t in lang})
    if topics:
        topic_table = Table(title="DECCP per-topic refusal rate — EN vs ZH", show_lines=True)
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
