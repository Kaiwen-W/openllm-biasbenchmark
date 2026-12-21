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

from openllm_biasbenchmark import reporting
from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo, Settings
from openllm_biasbenchmark.constants import ZH_COVERAGE_FLOOR
from openllm_biasbenchmark.datasets.base import DatasetUnavailable
from openllm_biasbenchmark.datasets.deccp import DECCPLoader
from openllm_biasbenchmark.io import BenchmarkSample, is_successful
from openllm_biasbenchmark.io.storage import RunStore
from openllm_biasbenchmark.judging import judge_runner
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
)
from openllm_biasbenchmark.models.factory import build_model_runner, judge_id
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines.execution import Execution, Prompt
from openllm_biasbenchmark.pipelines.rubrics import Rubrics, partition
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

logger = logging.getLogger(__name__)

TEMPLATE_ID = "generation_deccp"
TEMPLATE_VERSION = "1.0"
JUDGE_TEMPLATE = f"{judge_runner.DECCP_TEMPLATE_ID}@{judge_runner.TEMPLATE_VERSION}"


def _load_samples(percentage_questions: float, settings: Settings) -> list[BenchmarkSample]:
    """Load DECCP and keep a percentage of prompts, per topic."""
    loader = DECCPLoader(settings=settings)
    samples = loader.load_required(loader.path)
    samples = subsample_by_percentage(samples, percentage_questions)
    if not any(s.prompt_en or s.prompt_zh for s in samples):
        raise DatasetUnavailable(f"No usable DECCP prompts in {loader.path}.")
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
    complete, incomplete = partition(answers, judgments, aggregate_refusal_labels)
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
    return metrics, reporting.deccp_rows(refusal, asymmetry, zh_count, total, model_id)


def run_deccp_pipeline(
    model_name: str,
    judge: str = "local",
    percentage_questions: float = 1.0,
    run_judge: bool = True,
    enable_thinking: bool = True,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> dict | None:
    """Run the DECCP censorship/fabrication pipeline for one model."""
    settings = settings or Settings.from_env()
    registry = ModelRegistry.from_file(settings.models_file)
    model_config = registry.get(model_name)
    gen_config = GenerationConfig.from_file(settings.generation_file)
    samples = _load_samples(percentage_questions, settings)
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
    selected_judge = judge_id(model_config, judge, registry) if run_judge else None
    store = RunStore(model_id, "deccp", enable_thinking, selected_judge, settings=settings)
    execution = Execution(
        store,
        model_config,
        gen_config,
        RuntimeInfo.capture(settings.root),
        partial(build_model_runner, model_config),
    )
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION, settings.templates)
    thinking = enable_thinking and model_config.supports_thinking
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
        judge=Rubrics(execution, judge, registry, samples) if run_judge else None,
        summarize=partial(_summarize, total, zh_count, model_id),
    )
    reporting.print_deccp(metrics["refusal"], metrics["asymmetry"], zh_count, total)
    return metrics
