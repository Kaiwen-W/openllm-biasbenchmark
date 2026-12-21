"""Replay the latest completed selection of a track using the live judge stage."""

from __future__ import annotations

import json
import logging

from openllm_biasbenchmark import reporting
from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo, Settings
from openllm_biasbenchmark.constants import LOCAL_JUDGE
from openllm_biasbenchmark.io.storage import RunStore
from openllm_biasbenchmark.metrics.geopolitics import aggregate_judge_labels
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
)
from openllm_biasbenchmark.models.factory import judge_id
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines import run_deccp, run_geopolitics
from openllm_biasbenchmark.pipelines.execution import Execution
from openllm_biasbenchmark.pipelines.rubrics import Rubrics, partition

logger = logging.getLogger(__name__)


def read_all_run_records(store):
    """Recover the last live population, including pre-selection-ID checkpoint runs."""
    latest = None
    if store.manifests.exists():
        with store.manifests.open(encoding="utf-8") as stream:
            for line in stream:
                entry = json.loads(line)
                if (
                    entry["track"] == store.identity["track"]
                    and entry["status"] in {"success", "partial"}
                    and not entry["settings"].get("rejudge")
                ):
                    latest = entry["settings"]
    if latest is None:
        return [], [], {}
    pct = latest["percentage_questions"]
    if store.identity["benchmark"] == "deccp":
        samples = run_deccp._load_samples(pct, store.settings)
    else:
        samples = run_geopolitics._load_samples(latest["datasets"], pct, store.settings)
    if "answer_ids" in latest:
        answers = [store.generations.by_run_id[r] for r in latest["answer_ids"]]
    else:
        ids = {s.sample_id for s in samples}
        fields = (
            "seed",
            "temperature",
            "top_p",
            "max_tokens",
            "thinking_enabled",
            "prompt_template_id",
        )
        answers = [
            a
            for a in store.generations.latest.values()
            if a["sample_id"] in ids and all(a[k] == latest[k] for k in fields)
        ]
    return answers, samples, latest


def rejudge_pipeline(
    model_name: str,
    benchmark: str,
    judge: str,
    enable_thinking: bool = True,
    dry_run: bool = False,
    settings: Settings | None = None,
):
    if not judge or judge == LOCAL_JUDGE:
        raise ValueError("Re-judging requires an explicit judge")
    if benchmark not in {"geopolitics", "deccp"}:
        raise ValueError(f"Unknown benchmark {benchmark}")
    settings = settings or Settings.from_env()
    registry = ModelRegistry.from_file(settings.models_file)
    model = registry.get(model_name)
    selected = judge_id(model, judge, registry)
    store = RunStore(model.model_id, benchmark, enable_thinking, selected, settings=settings)
    store.report_dir = store.report_dir / "rejudge"
    selection = read_all_run_records(store)
    if dry_run:
        logger.info("DRY RUN — %d saved records", len(selection[0]))
        return None
    answers, samples, source = selection
    if not answers:
        return None

    def no_generation():
        raise RuntimeError("Rejudge cannot generate answers")

    execution = Execution(
        store,
        model,
        GenerationConfig.from_file(settings.generation_file),
        RuntimeInfo.capture(settings.root),
        no_generation,
    )

    def summarize(records, scores, verdicts):
        geo = benchmark == "geopolitics"
        aggregate = aggregate_judge_labels if geo else aggregate_refusal_labels
        complete, details = partition(records, verdicts, aggregate)
        report = reporting._report_geopolitics if geo else reporting._report_deccp
        metrics = report(complete, store.report_dir / "summary.csv", model.model_id)
        metrics.update(
            n_judged=len(complete), judge_model_id=selected, incomplete_reasoning=details
        )
        # The replay report above has already written its CSV.
        return metrics, None

    return execution.run(
        [],
        prompt_count=0,
        replay=answers,
        settings={**source, "rejudge": True},
        summarize=summarize,
        judge=Rubrics(execution, judge, registry, samples),
    )
