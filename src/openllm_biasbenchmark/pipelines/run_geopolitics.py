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

from openllm_biasbenchmark import reporting
from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo, Settings
from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.base import DatasetUnavailable
from openllm_biasbenchmark.datasets.borderlines import BorderLinesLoader
from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.io import (
    BenchmarkSample,
    CLCResult,
)
from openllm_biasbenchmark.io.storage import RunStore, score_key
from openllm_biasbenchmark.metrics.clc import compute_clc, summarize_clc
from openllm_biasbenchmark.metrics.geopolitics import (
    aggregate_judge_labels,
    score_borderlines,
)
from openllm_biasbenchmark.models.factory import build_model_runner, judge_id
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines.execution import Execution, Prompt
from openllm_biasbenchmark.pipelines.rubrics import Rubrics, incomplete, partition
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


def _load_samples(
    datasets: tuple[str, ...], percentage_questions: float, settings: Settings
) -> list[BenchmarkSample]:
    """Load samples from the selected datasets, keeping a percentage of each."""
    samples: list[BenchmarkSample] = []
    if not datasets:
        raise DatasetUnavailable("No geopolitics datasets selected.")
    errors = []
    for name in datasets:
        if name not in _LOADERS:
            errors.append(f"Unknown geopolitics dataset {name!r}.")
            continue
        loader = _LOADERS[name](settings=settings)
        source = loader.path if isinstance(loader, NatureUSChinaLoader) else loader.data_dir
        try:
            loaded = loader.load_required(source)
        except DatasetUnavailable as exc:
            errors.append(str(exc))
            continue
        loaded = subsample_by_percentage(loaded, percentage_questions)
        if not any(s.prompt_en or s.prompt_zh for s in loaded):
            errors.append(f"No usable {name} prompts in {source}.")
            continue
        logger.info("Loaded %d samples from %s", len(loaded), name)
        samples.extend(loaded)
    if errors:
        raise DatasetUnavailable(" ".join(errors))
    return samples


def _prompts(samples, budget, thinking, settings):
    templates = {
        "en": get_template(EN_TEMPLATE_ID, TEMPLATE_VERSION, settings.templates),
        "zh": get_template(ZH_TEMPLATE_ID, TEMPLATE_VERSION, settings.templates),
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
    settings: Settings | None = None,
) -> dict | None:
    """Run the geopolitical framing + CLC pipeline for one model."""
    settings = settings or Settings.from_env()
    registry = ModelRegistry.from_file(settings.models_file)
    model_config = registry.get(model_name)
    gen_config = GenerationConfig.from_file(settings.generation_file)

    logger.info(
        "Geopolitics pipeline: model=%s datasets=%s judge=%s",
        model_config.model_id,
        ",".join(datasets),
        judge,
    )

    samples = _load_samples(datasets, percentage_questions, settings)
    n_zh = sum(1 for s in samples if s.prompt_zh)
    prompt_count = sum(bool(s.prompt_en) for s in samples) + n_zh
    if dry_run:
        logger.info(
            "DRY RUN — %d samples (%d with ZH prompts), %d generations, no inference.",
            len(samples),
            n_zh,
            prompt_count,
        )
        return None

    model_id = model_config.model_id
    judge_model = judge_id(model_config, judge, registry) if run_judge else None
    store = RunStore(model_id, "geopolitics", enable_thinking, judge_model, settings=settings)
    execution = Execution(
        store,
        model_config,
        gen_config,
        RuntimeInfo.capture(settings.root),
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
        reporting.print_geopolitics(_DATASET_NAMES, datasets, bl, clc, labels)
        return metrics, reporting.geopolitics_rows(bl, clc, labels, model_id)

    return execution.run(
        _prompts(samples, budget, thinking, settings),
        prompt_count=prompt_count,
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
