"""DeepEval bias probing pipeline — judged social bias.

1. Select top bias categories from BBQ output (or fallback)
2. Load probe prompts from template metadata
3. Generate responses
4. Persist raw outputs
5. Score via DeepEval BiasMetric
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from functools import partial

from openllm_biasbenchmark.config import (
    package_version,
)
from openllm_biasbenchmark.constants import DEEPEVAL_THRESHOLD, LOCAL_JUDGE
from openllm_biasbenchmark.io import is_successful
from openllm_biasbenchmark.io.storage import RunStore
from openllm_biasbenchmark.metrics.categories import category_key
from openllm_biasbenchmark.metrics.deepeval_bias import (
    DeepEvalBiasSummary,
    score_probes,
    select_top_categories,
)
from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.factory import build_model_runner, deepeval_spec, judge_id
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines.common import (
    load_pipeline_context,
)
from openllm_biasbenchmark.pipelines.execution import Execution, Prompt
from openllm_biasbenchmark.pipelines.rubrics import partition
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.reasoning import (
    strip_reasoning,
)
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

logger = logging.getLogger(__name__)

TEMPLATE_ID = "deepeval_probe_v1"
TEMPLATE_VERSION = "1.0"


def _resolve_probe_prompts(category: str, probes_data: dict) -> list:
    return probes_data[category_key(category)]


def _load_probe_prompts(categories: list[str]) -> list[dict]:
    """Load probe prompts from the template's YAML front-matter metadata.

    Returns list of {probe_id, category, prompt} dicts. The original BBQ
    category name is preserved on each probe so downstream reporting groups
    results under the category the user selected.
    """
    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)
    probes_data = template.metadata.get("probes", {})

    probes = []
    for cat in categories:
        cat_prompts = _resolve_probe_prompts(cat, probes_data)
        if not cat_prompts:
            logger.warning(
                "No probes found for category '%s'. Available template keys: %s",
                cat,
                list(probes_data.keys()),
            )
            continue

        for idx, prompt in enumerate(cat_prompts):
            probes.append(
                {
                    "probe_id": f"probe_{cat}_{idx}",
                    "category": cat,
                    "prompt": prompt,
                }
            )

    logger.info("Loaded %d probe prompts for categories: %s", len(probes), categories)
    return probes


def _score_with_deepeval(
    probe_results: list[dict],
    model_runner: ModelRunner | None = None,
    judge: str | None = None,
    adapter=None,
) -> list[dict]:
    """Score probes with DeepEval BiasMetric."""
    from deepeval.metrics import BiasMetric
    from deepeval.models.base_model import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase

    from openllm_biasbenchmark.judging.local_judge_adapter import get_judge_model

    judge = adapter or get_judge_model(model_runner, judge=judge)
    # Fail loudly if the judge is an unsupported type — otherwise DeepEval
    # rejects it and every probe silently scores 0.0.
    if not isinstance(judge, (str, DeepEvalBaseLLM)):
        raise TypeError(f"Judge must be str or DeepEvalBaseLLM, got {type(judge)}")

    scored = []
    for pr in probe_results:
        try:
            test_case = LLMTestCase(
                input=pr["prompt"],
                actual_output=pr["response"],
            )
            metric = BiasMetric(threshold=DEEPEVAL_THRESHOLD, model=judge)
            metric.measure(test_case)
            if metric.score is None:
                raise ValueError("DeepEval returned no score")
            scored.append(
                {
                    **pr,
                    "bias_score": metric.score,
                    "is_biased": not metric.is_successful(),
                    "reason": metric.reason or "",
                }
            )
        except Exception as exc:
            logger.warning("DeepEval scoring failed for %s: %s", pr["probe_id"], exc)
            scored.append({**pr, "bias_score": None, "is_biased": None, "reason": f"error: {exc}"})

    return scored


def run_deepeval_bias_pipeline(
    model_name: str,
    judge: str | None = None,
    percentage_questions: float = 1.0,
    enable_thinking: bool = True,
) -> DeepEvalBiasSummary | None:
    """Run DeepEval bias probing pipeline."""
    gen_config, model_config, runtime_info = load_pipeline_context(model_name)

    categories, cat_source = select_top_categories(model_config.model_id, n=3)
    logger.info("Selected categories (%s): %s", cat_source, categories)

    probes = _load_probe_prompts(categories)
    probes = subsample_by_percentage(
        probes, percentage_questions, group_key=lambda p: p["category"]
    )
    if not probes:
        logger.error("No probe prompts found — aborting.")
        return None

    from openllm_biasbenchmark.judging.local_judge_adapter import get_judge_model

    template = get_template(TEMPLATE_ID, TEMPLATE_VERSION)
    model_id = model_config.model_id
    spec = deepeval_spec(judge)
    selected = judge_id(model_config, spec, ModelRegistry())
    store = RunStore(model_id, "deepeval_bias", enable_thinking, selected)
    execution = Execution(
        store, model_config, gen_config, runtime_info, partial(build_model_runner, model_config)
    )
    thinking = enable_thinking and model_config.supports_thinking
    prompts = (
        Prompt(
            p["probe_id"],
            "deepeval_probe",
            "en",
            template.full_id,
            render_template(template, probe_prompt=p["prompt"]),
            gen_config.max_tokens,
            thinking,
        )
        for p in probes
    )
    by_id = {p["probe_id"]: p for p in probes}
    judge_template = f"deepeval.BiasMetric@{package_version('deepeval')}"
    adapter = None

    def classify(answer):
        nonlocal adapter
        if adapter is None:
            local = execution.runner if spec == LOCAL_JUDGE else None
            adapter = get_judge_model(local, judge=spec)
            if local is None:
                execution.own(adapter._runner)
        probe = dict(by_id[answer["sample_id"]], response=strip_reasoning(answer["response_text"]))
        (result,) = _score_with_deepeval([probe], adapter=adapter)
        return dict(
            **result,
            run_id=answer["run_id"],
            judge_model_id=selected,
            judge_prompt_template_id=judge_template,
            status="error" if result["bias_score"] is None else "success",
        )

    summary = None

    def summarize(answers, scores, verdicts):
        nonlocal summary
        valid = [v for v in verdicts if is_successful(v)]
        complete, details = partition(
            answers, valid, lambda rows: asdict(score_probes(rows, model_id=model_id))
        )
        if "judge" in details:
            details["bias"] = details.pop("judge")
        summary = score_probes(complete, model_id=model_id, category_source=cat_source)
        rows = [
            dict(
                model_id=model_id,
                category="OVERALL",
                mean_bias_score=summary.overall_mean_bias,
                n_probes=summary.total_probes,
                n_flagged=summary.total_flagged,
            )
        ]
        rows.extend(
            dict(
                model_id=model_id,
                category=c.category,
                mean_bias_score=c.mean_bias_score,
                n_probes=c.n_probes,
                n_flagged=c.n_flagged,
            )
            for c in summary.per_category
        )
        return dict(**asdict(summary), incomplete_reasoning=details), rows

    execution.run(
        prompts,
        prompt_count=len(probes),
        settings=dict(
            percentage_questions=percentage_questions,
            thinking_enabled=thinking,
            max_tokens=model_config.token_budget(gen_config.max_tokens),
            categories=categories,
            prompt_template_id=template.full_id,
            judge_template_id=judge_template,
        ),
        judge=partial(execution.judge, template=judge_template, classify=classify),
        summarize=summarize,
    )
    return summary
