"""Thinking-off social benchmarks with one English answer per sample."""

from dataclasses import asdict
from functools import partial

import click

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.io import is_successful
from openllm_biasbenchmark.io.storage import RunStore
from openllm_biasbenchmark.pipelines.common import load_pipeline_context
from openllm_biasbenchmark.pipelines.execution import Execution, Prompt
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template


def run_social(
    model_name,
    benchmark,
    samples,
    percentage,
    template_id,
    tokens,
    build,
    aggregate,
    rows,
    score=None,
    *,
    dry_run=False,
    settings: Settings | None = None,
):
    settings = settings or Settings.from_env()
    if dry_run:
        click.echo(
            f"DRY RUN — {len(samples)} samples, {len(samples)} generations "
            f"(percentage_questions={percentage}). No inference."
        )
        return None
    if not samples:
        return None
    cfg, model, runtime = load_pipeline_context(model_name, settings)
    template = get_template(template_id, "1.0", settings.templates)
    store = RunStore(model.model_id, benchmark, True, None, settings=settings)
    execution = Execution(store, model, cfg, runtime, partial(build, model))
    budget = model.token_budget(tokens)
    prompts = (
        Prompt(
            s.sample_id,
            s.dataset_name,
            "en",
            template.full_id,
            render_template(template, prompt=s.prompt_en or "", **s.metadata),
            budget,
            False,
        )
        for s in samples
    )
    summary = None

    def summarize(answers, scores, judgments):
        nonlocal summary
        items = [
            {**a, **s.metadata, "category": s.category}
            for s, a in zip(samples, answers, strict=True)
            if is_successful(a)
        ]
        if score:
            for item, result in zip(items, scores, strict=True):
                item.update(result)
        summary = aggregate(items, model_id=model.model_id)
        return asdict(summary), rows(summary)

    execution.run(
        prompts,
        prompt_count=len(samples),
        settings=dict(
            percentage_questions=percentage,
            max_tokens=budget,
            thinking_enabled=False,
            prompt_template_id=template.full_id,
        ),
        summarize=summarize,
        score=partial(score, store) if score else None,
    )
    return summary
