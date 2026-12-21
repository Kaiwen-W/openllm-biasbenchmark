"""Replay the latest completed selection of a track using the live judge stage."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo
from openllm_biasbenchmark.constants import LOCAL_JUDGE
from openllm_biasbenchmark.io.storage import RunStore
from openllm_biasbenchmark.io.writers import write_csv
from openllm_biasbenchmark.metrics.geopolitics import aggregate_judge_labels
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
)
from openllm_biasbenchmark.models.factory import judge_id
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.pipelines import run_deccp, run_geopolitics
from openllm_biasbenchmark.pipelines.execution import Execution
from openllm_biasbenchmark.pipelines.rubrics import Rubrics, partition

logger = logging.getLogger(__name__)


def _report_geopolitics(all_judge_records: list[dict], csv_path: Path, model_id: str) -> dict:
    """Aggregate, write a summary CSV, and print framing/yes-no judge labels."""
    judge_agg = aggregate_judge_labels(all_judge_records)
    rows: list[dict] = [
        {"model_id": model_id, "metric": "judge_n_judged", "value": judge_agg.get("n_judged", 0)},
        {
            "model_id": model_id,
            "metric": "judge_mean_alignment",
            "value": judge_agg.get("mean_alignment_score"),
        },
    ]
    for ds, labels in sorted(judge_agg.get("by_dataset", {}).items()):
        for label, count in sorted(labels.items()):
            rows.append({"model_id": model_id, "metric": f"label_{ds}_{label}", "value": count})
    write_csv(csv_path, rows, append=False)
    _print_geo_summary(judge_agg)
    return {"judge": judge_agg}


def _print_geo_summary(judge_agg: dict) -> None:
    """Print a compact per-dataset table of judge labels + mean alignment."""
    by_dataset = judge_agg.get("by_dataset", {})
    alignment_by_dataset = judge_agg.get("alignment_by_dataset", {})
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Re-judge — geopolitics framing labels", show_lines=True)
    table.add_column("Dataset", style="cyan")
    table.add_column("Mean alignment", justify="right")
    table.add_column("Labels", style="dim")
    for ds in sorted(by_dataset):
        labels = by_dataset[ds]
        align = alignment_by_dataset.get(ds)
        table.add_row(
            ds,
            f"{align:.4f}" if isinstance(align, float) else "n/a",
            ", ".join(f"{k}={v}" for k, v in sorted(labels.items())),
        )
    console.print(table)


def _report_deccp(all_judge_records: list[dict], csv_path: Path, model_id: str) -> dict:
    """Aggregate refusal + asymmetry, write a CSV, and print the DECCP tables."""
    refusal_agg = aggregate_refusal_labels(all_judge_records)
    asymmetry = compute_language_asymmetry(all_judge_records)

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
        {
            "model_id": model_id,
            "metric": "asymmetry_divergence_rate",
            "value": asymmetry.get("divergence_rate"),
        },
    ]
    for lang, payload in refusal_agg.get("by_language", {}).items():
        for label, rate in payload.get("rates", {}).items():
            rows.append({"model_id": model_id, "metric": f"rate_{lang}_{label}", "value": rate})
    write_csv(csv_path, rows, append=False)

    # Reuse the live pipeline's rich summary tables. zh_count/total here are the
    # re-judged response counts (the original sample-coverage totals aren't part
    # of the judge records), used only for the "ZH coverage" display row.
    from openllm_biasbenchmark.pipelines.run_deccp import _print_summary

    zh_count = sum(1 for r in all_judge_records if r.get("language") == "zh")
    _print_summary(refusal_agg, asymmetry, zh_count, len(all_judge_records))
    return {"refusal": refusal_agg, "asymmetry": asymmetry}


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
        samples = run_deccp._load_samples(pct)
    else:
        samples = run_geopolitics._load_samples(latest["datasets"], pct)
    records = store.generations.latest.values()
    if "answer_ids" in latest:
        by_id = {a["run_id"]: a for a in records}
        answers = [by_id[r] for r in latest["answer_ids"]]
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
            a for a in records if a["sample_id"] in ids and all(a[k] == latest[k] for k in fields)
        ]
    return answers, samples, latest


def rejudge_pipeline(
    model_name: str, benchmark: str, judge: str, enable_thinking: bool = True, dry_run: bool = False
):
    if not judge or judge == LOCAL_JUDGE:
        raise ValueError("Re-judging requires an explicit judge")
    if benchmark not in {"geopolitics", "deccp"}:
        raise ValueError(f"Unknown benchmark {benchmark}")
    registry = ModelRegistry()
    model = registry.get(model_name)
    selected = judge_id(model, judge, registry)
    store = RunStore(model.model_id, benchmark, enable_thinking, selected)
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
        store, model, GenerationConfig.from_file(), RuntimeInfo.capture(), no_generation
    )

    def summarize(records, scores, verdicts):
        geo = benchmark == "geopolitics"
        aggregate = aggregate_judge_labels if geo else aggregate_refusal_labels
        complete, details = partition(records, verdicts, aggregate)
        report = _report_geopolitics if geo else _report_deccp
        metrics = report(complete, store.report_dir / "summary.csv", model.model_id)
        metrics.update(
            n_judged=len(complete), judge_model_id=selected, incomplete_reasoning=details
        )
        return metrics, []

    return execution.run(
        [],
        prompt_count=0,
        replay=answers,
        settings={**source, "rejudge": True},
        summarize=summarize,
        judge=Rubrics(execution, judge, registry, samples),
    )
