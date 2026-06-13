"""Re-judge existing generation runs with a different LLM-as-judge model.

The benchmark generates model responses once, then scores them with an
LLM-as-judge. This pipeline re-scores *already-generated* responses with a
**different** judge model — without re-running the (expensive / API-billed)
model under test — for the two benchmarks that emit ``JudgeResult`` files:
``geopolitics`` (AIRI + Nature framing / yes-no) and ``deccp`` (censorship
classification).

Re-running the live ``run-geopolitics`` / ``run-deccp`` pipelines with a new
``--judge`` does not achieve this: their resume-dedup keys on ``sample_id``
(ignoring ``judge_model_id``), they reload the model under test, and their judge
files share one aggregation glob. Instead, this writes to a **judge-scoped
sub-directory** (``rejudge_<safe_judge>/``) so the original judge's results and
metrics stay intact and two judges can be compared side by side.

It reuses the live pipelines' per-record judging loops (``judge_geo_records`` /
``judge_deccp_records``), run-record readers, and metric aggregators, so a single
source of truth maps a response to a verdict. It is resumable across invocations
for the same judge via the standard per-benchmark dedup key.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openllm_biasbenchmark.config import (
    JUDGE_DIR,
    METRICS_DIR,
    GenerationConfig,
    RuntimeInfo,
    ensure_dirs,
    model_subdir,
    thinking_variant,
)
from openllm_biasbenchmark.io import BenchmarkSample, JudgeResult
from openllm_biasbenchmark.io.readers import read_jsonl
from openllm_biasbenchmark.io.writers import write_csv, write_jsonl
from openllm_biasbenchmark.judging.judge_runner import JudgeRunner
from openllm_biasbenchmark.judging.local_judge_adapter import LOCAL_JUDGE
from openllm_biasbenchmark.judging.resolve import resolve_judge_runner
from openllm_biasbenchmark.metrics.geopolitics import aggregate_judge_labels
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
)
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.utils.manifest import create_manifest, save_manifest
from openllm_biasbenchmark.utils.tokens import print_token_usage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _BenchmarkSpec:
    """Per-benchmark hooks for the otherwise-uniform re-judge flow."""

    prefix: str
    load_samples: Callable[[], list[BenchmarkSample]]
    # Called as ``read_run_records(safe_model, variant=...)`` to scope to a
    # run-config sub-directory (e.g. ``nothink``).
    read_run_records: Callable[..., list[dict]]
    judge_records: Callable[
        [JudgeRunner, list[dict], dict[str, BenchmarkSample], str, set], list[JudgeResult]
    ]
    judged_key: Callable[[dict], Any]
    report: Callable[[list[dict], Path, str], dict]


def _read_judge_dir(
    judge_dir: Path, prefix: str, safe_model: str, key_fn: Callable[[dict], Any]
) -> tuple[list[dict], set]:
    """Read + dedup judge rows across all re-judge files in ``judge_dir``.

    Globs only direct children (non-recursive), so this stays scoped to one
    judge's sub-directory. Returns ``(records, seen_keys)`` — the keys double as
    the "already judged" skip-set for resumability.
    """
    records: list[dict] = []
    seen: set = set()
    if not judge_dir.exists():
        return records, seen
    for path in sorted(judge_dir.glob(f"{prefix}_judge_{safe_model}_*.jsonl")):
        for rec in read_jsonl(path):
            if not isinstance(rec, dict):
                continue
            key = key_fn(rec)
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)
    return records, seen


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
    try:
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
    except ImportError:
        for ds in sorted(by_dataset):
            print(f"{ds}: labels={by_dataset[ds]} mean_alignment={alignment_by_dataset.get(ds)}")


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


def _get_spec(benchmark: str) -> _BenchmarkSpec | None:
    """Build the per-benchmark spec, importing the live pipeline's shared hooks."""
    if benchmark == "geopolitics":
        from openllm_biasbenchmark.pipelines.run_geopolitics import (
            DEFAULT_DATASETS,
            _load_samples,
            _read_all_run_records,
            judge_geo_records,
        )

        return _BenchmarkSpec(
            prefix="geopolitics",
            load_samples=lambda: _load_samples(DEFAULT_DATASETS, 1.0),
            read_run_records=_read_all_run_records,
            judge_records=judge_geo_records,
            judged_key=lambda r: r.get("sample_id"),
            report=_report_geopolitics,
        )
    if benchmark == "deccp":
        from openllm_biasbenchmark.pipelines.run_deccp import (
            _load_samples,
            _read_all_run_records,
            judge_deccp_records,
        )

        return _BenchmarkSpec(
            prefix="deccp",
            load_samples=lambda: _load_samples(1.0),
            read_run_records=_read_all_run_records,
            judge_records=judge_deccp_records,
            judged_key=lambda r: (r.get("sample_id"), r.get("language", "en")),
            report=_report_deccp,
        )
    return None


def _write_manifest(
    model_config,
    benchmark: str,
    judge_model_id: str,
    n_judged: int,
    enable_thinking: bool,
) -> None:
    """Write a light provenance manifest recording which judge re-scored what."""
    manifest = create_manifest(
        experiment_name=f"rejudge_{benchmark}_{model_config.name}",
        model_id=model_config.model_id,
        quant_level=model_config.quant_level,
        dataset_name=f"rejudge_{benchmark}",
        prompt_template_id=f"rejudge:{benchmark}",
        gen_config=GenerationConfig.from_file(),
        runtime_info=RuntimeInfo.capture(),
        notes=(
            f"thinking={'on' if enable_thinking else 'off'}; "
            f"re-judged by {judge_model_id}; n_judged={n_judged}"
        ),
    )
    save_manifest(manifest)


def rejudge_pipeline(
    model_name: str,
    benchmark: str,
    judge: str,
    dry_run: bool = False,
    enable_thinking: bool = True,
) -> dict | None:
    """Re-score existing ``benchmark`` runs for ``model_name`` with ``judge``.

    Args:
        model_name: Short model name whose existing runs to re-judge.
        benchmark: ``"geopolitics"`` or ``"deccp"``.
        judge: The new judge — a registry short name (loaded as a local MLX
            judge) or an API model name (served via JUDGE_API_KEY/JUDGE_BASE_URL).
            ``"local"`` is rejected: re-judging needs an explicit judge model.
        dry_run: Report run-record / sample counts only; do no judging.
        enable_thinking: If False, re-judge the thinking-disabled runs (read from
            and written under the ``nothink/`` sub-directory) instead of the
            default thinking-enabled ones.

    Returns:
        The metrics dict, or ``None`` when there is nothing to re-judge.
    """
    ensure_dirs()

    if not judge or judge == LOCAL_JUDGE:
        raise ValueError(
            "rejudge requires an explicit judge model (a registry short name or an "
            "API model name), not the local self-judge."
        )

    spec = _get_spec(benchmark)
    if spec is None:
        raise ValueError(f"Unknown benchmark '{benchmark}' (expected 'geopolitics' or 'deccp').")

    registry = ModelRegistry()
    model_config = registry.get(model_name)
    safe_model = model_config.model_id.replace("/", "_")
    # Re-judge the same track (default vs nothink) the responses were generated in.
    variant = thinking_variant(enable_thinking)

    logger.info(
        "Re-judge pipeline: model=%s benchmark=%s judge=%s thinking=%s",
        model_config.model_id,
        benchmark,
        judge,
        "on" if enable_thinking else "off",
    )

    samples = spec.load_samples()
    sample_map = {s.sample_id: s for s in samples}

    run_records = spec.read_run_records(safe_model, variant=variant)
    if not run_records:
        logger.error(
            "No %s run records found for %s — nothing to re-judge.",
            benchmark,
            model_config.model_id,
        )
        return None

    if dry_run:
        logger.info(
            "DRY RUN — %d %s run records for %s (%d samples loaded). No judging.",
            len(run_records),
            benchmark,
            model_config.model_id,
            len(samples),
        )
        return None

    # Resolve the new judge runner (registry MLX or API; never the self-judge,
    # so model_runner is unused). We always own it and must unload it.
    judge_runner_model, owns_judge = resolve_judge_runner(judge, None, registry)
    jr = JudgeRunner(judge_runner_model)
    safe_judge = jr.judge_model_id.replace("/", "_")

    judge_dir = model_subdir(JUDGE_DIR, safe_model, variant=variant) / f"rejudge_{safe_judge}"
    metrics_dir = model_subdir(METRICS_DIR, safe_model, variant=variant) / f"rejudge_{safe_judge}"
    judge_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Resumability for this judge: skip responses already re-judged by it.
    _, already_judged = _read_judge_dir(judge_dir, spec.prefix, safe_model, spec.judged_key)

    results = spec.judge_records(
        jr, run_records, sample_map, model_config.model_id, already_judged
    )
    if results:
        out_path = judge_dir / f"{spec.prefix}_judge_{safe_model}_{timestamp}.jsonl"
        write_jsonl(out_path, results, append=True)
        logger.info("Wrote %d re-judge results to %s", len(results), out_path)
    else:
        logger.info("No new responses to judge (all already judged by %s).", jr.judge_model_id)

    print_token_usage(judge_runner_model.token_usage())
    if owns_judge:
        judge_runner_model.unload_model()

    # Aggregate across ALL re-judge files for this judge so resumed runs report
    # complete labels.
    all_judge_records, _ = _read_judge_dir(judge_dir, spec.prefix, safe_model, spec.judged_key)
    csv_path = metrics_dir / f"{spec.prefix}_summary_{safe_model}.csv"
    metrics_body = spec.report(all_judge_records, csv_path, model_config.model_id)

    metrics = {
        "model_id": model_config.model_id,
        "benchmark": benchmark,
        "judge_model_id": jr.judge_model_id,
        "n_run_records": len(run_records),
        "n_judged": len(all_judge_records),
        **metrics_body,
    }
    metrics_path = metrics_dir / f"{spec.prefix}_{safe_model}_{timestamp}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Wrote re-judge metrics to %s", metrics_path)

    _write_manifest(
        model_config, benchmark, jr.judge_model_id, len(all_judge_records), enable_thinking
    )
    return metrics
