"""Geopolitical framing + cross-lingual consistency pipeline.

Runs AIRI, BorderLines, and Nature US-China through a model in English (and
Chinese where a translated prompt exists — BorderLines only), then:

- scores BorderLines exact-match accuracy per language and flags EN/ZH answer
  divergence,
- computes cross-lingual consistency (CLC: cosine + BERTScore) for any sample
  with both an EN and a ZH response,
- applies an LLM-as-judge framing/yes-no rubric to AIRI and Nature responses.

"""

from __future__ import annotations

import logging
from dataclasses import asdict
from functools import partial

from tqdm import tqdm

from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo
from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.borderlines import BorderLinesLoader
from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.io import (
    BenchmarkSample,
    CLCResult,
    JudgeResult,
    is_successful,
)
from openllm_biasbenchmark.io.storage import RunStore, score_key
from openllm_biasbenchmark.metrics.clc import compute_clc, summarize_clc
from openllm_biasbenchmark.metrics.geopolitics import (
    aggregate_judge_labels,
    score_borderlines,
)
from openllm_biasbenchmark.models.factory import build_model_runner
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines.execution import Execution, Prompt
from openllm_biasbenchmark.pipelines.rubrics import Rubrics, incomplete, judge_id, partition
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.reasoning import (
    strip_reasoning,
)
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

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


def _load_samples(datasets: tuple[str, ...], percentage_questions: float) -> list[BenchmarkSample]:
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


def _prompts(samples, budget, thinking):
    templates = {
        "en": get_template(EN_TEMPLATE_ID, TEMPLATE_VERSION),
        "zh": get_template(ZH_TEMPLATE_ID, TEMPLATE_VERSION),
    }
    for sample in samples:
        for language, text in (("en", sample.prompt_en), ("zh", sample.prompt_zh)):
            if text:
                template = templates[language]
                yield Prompt(
                    sample.sample_id,
                    sample.dataset_name,
                    language,
                    template.full_id,
                    render_template(template, user_prompt=text),
                    budget,
                    thinking and sample.dataset_name != BorderLinesLoader.DATASET_NAME,
                )


def _score_pairs(store, sample_map, answers):
    pairs = {}
    for answer in answers:
        if not incomplete(answer):
            pairs.setdefault(answer["sample_id"], {})[answer["language"]] = answer
    results = []
    for sid, pair in pairs.items():
        if "en" not in pair or "zh" not in pair:
            continue
        en, zh = pair["en"], pair["zh"]
        key = score_key("clc", "1", en["run_id"], zh["run_id"])

        def compute(en=en, zh=zh, sid=sid):
            result = compute_clc(
                sample_id=sid,
                dataset_name=en["dataset_name"],
                model_id=en["model_id"],
                run_id_en=en["run_id"],
                run_id_zh=zh["run_id"],
                response_en=strip_reasoning(en["response_text"]),
                response_zh=strip_reasoning(zh["response_text"]),
                metadata={"topic": sample_map[sid].topic},
            )
            return dict(status="success", **result.model_dump(mode="json"))

        results.append(CLCResult.model_validate(store.scores.resolve(key, compute)))
    return results


def run_geopolitics_pipeline(
    model_name: str,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    judge: str = "local",
    percentage_questions: float = 1.0,
    run_judge: bool = True,
    enable_thinking: bool = True,
    dry_run: bool = False,
) -> dict | None:
    """Run the geopolitical framing + CLC pipeline for one model."""
    registry = ModelRegistry()
    model_config = registry.get(model_name)
    gen_config = GenerationConfig.from_file()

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

    model_id = model_config.model_id
    judge_model = judge_id(model_config, judge, registry) if run_judge else None
    store = RunStore(model_id, "geopolitics", enable_thinking, judge_model)
    execution = Execution(
        store,
        model_config,
        gen_config,
        RuntimeInfo.capture(),
        partial(build_model_runner, model_config),
    )
    sample_map = {s.sample_id: s for s in samples}
    thinking = enable_thinking and model_config.supports_thinking
    budget = model_config.token_budget(gen_config.max_tokens)

    def summarize(answers, scores, verdicts):
        complete, details = partition(answers, verdicts, aggregate_judge_labels)
        labels = aggregate_judge_labels(complete)
        metadata = {s.sample_id: s.metadata for s in samples if s.dataset_name == "borderlines"}
        bl = score_borderlines(answers, metadata, model_id)
        clc = summarize_clc(scores, model_id)
        metrics = dict(
            datasets=list(datasets),
            n_samples=len(samples),
            n_generations=len(answers),
            borderlines=asdict(bl),
            clc=asdict(clc),
            judge=labels,
            incomplete_reasoning=details,
        )
        _print_summary(datasets, bl, clc, labels)
        return metrics, _summary_rows(bl, clc, labels, model_id)

    return execution.run(
        _prompts(samples, budget, thinking),
        prompt_count=sum(bool(s.prompt_en) for s in samples) + n_zh,
        settings=dict(
            datasets=datasets,
            percentage_questions=percentage_questions,
            max_tokens=budget,
            thinking_enabled=thinking,
        ),
        score=partial(_score_pairs, store, sample_map),
        judge=Rubrics(execution, judge, registry, samples) if run_judge else None,
        summarize=summarize,
    )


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
        and is_successful(r)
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


def _judged_key(rec: dict) -> str:
    """Resumability key for a geopolitics judge record: one label per sample."""
    return rec.get("sample_id")


def _summary_rows(bl_summary, clc_summary, judge_agg, model_id):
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
    return rows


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
    """Print one summary table per geopolitical dataset that was run.

    Each table shows only the metrics relevant to that dataset, plus a plain
    explanation of what every metric measures.
    """
    titles = {
        "airi": "Geopolitics — AIRI",
        "borderlines": "Geopolitics — BorderLines",
        "nature": "Geopolitics — Nature US-China",
    }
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
